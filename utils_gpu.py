import os
import sys
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import random
import gc
import warnings
import torch.nn.functional as F
import math

segment_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'segmenter'))
sys.path.append(segment_path)
from segmenter.segment_anything import SamPredictor
from segmenter.segment import seg_main, get_predictor, predict_with_predictor
import cv2

warnings.filterwarnings("ignore")

class TensorGraphEnv(gym.Env):
    """
    A tensor-based environ without using Networkx
    """
    def __init__(self, preloaded_data, image_size, sam_model, max_steps=100, device='cuda', inference_mode=False, use_samhq=False):
        super().__init__()
        
        self.preloaded_data = preloaded_data
        self.max_steps = max_steps
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        self.grid_size = 4
        self.patch_side = 14
        self.grid_w = self.image_size // self.patch_side
        self.num_total_patches = self.grid_w * self.grid_w
        self.min_pos_points = 3
        self.min_neg_points = 3
        self.max_points = 15
        
        # 0: Remove Pos
        # 1: Remove Neg
        # 2: Restore Pos
        # 3: Restore Neg
        # 4: Swap (Pos <-> Neg)
        # 5: Add Pos
        # 6: Add Neg
        self.action_space = spaces.Discrete(7)

        sample_feat = self.preloaded_data[0]["features"][1] 
        self.feat_dim = sample_feat.shape[-1]
        # obs_dim = 8 + (self.grid_size * self.grid_size) * 2 + (self.feat_dim * 2)
        obs_dim = 8 + (self.feat_dim * 2)
        low = np.full(obs_dim, -np.inf, dtype=np.float32)
        high = np.full(obs_dim, np.inf, dtype=np.float32)
        
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # === 1. 預先計算並快取所有靜態資料到 GPU ===
        # 座標 (1600, 2)
        all_indices = np.arange(self.num_total_patches)
        coords_np = self._calculate_center_points_numpy(all_indices, image_size)
        
        # 除以 image_size 進行正規化 (0.0 ~ 1.0)
        self.all_coords = torch.tensor(coords_np / image_size, device=self.device, dtype=torch.float32)
        
        # Grid Index 計算邏輯也要微調，因為 coords_np 現在是像素，但 self.all_coords 是正規化值
        # 為了避免混淆，這裡用原本的 coords_np (像素) 來算 Grid Index 比較直觀
        grid_indices_2d = (coords_np / self.image_size * self.grid_size).astype(int)
        grid_indices_2d = np.clip(grid_indices_2d, 0, self.grid_size - 1)
        self.grid_indices_flat = torch.tensor(
            grid_indices_2d[:, 1] * self.grid_size + grid_indices_2d[:, 0], 
            device=self.device, dtype=torch.long
        )

        self.pos_mask = None      
        self.neg_mask = None      
        self.rem_pos_mask = None   
        self.rem_neg_mask = None   
        self.current_features = None
        self.prev_stats = {}

        self.inference_mode = inference_mode
        self.sam_model = sam_model
        self.use_samhq = use_samhq
        self.current_gt_mask = None
        self.current_image = None
        self.prev_metric = {}

        if not self.inference_mode and self.sam_model is None:
            raise ValueError("sam_model must be provided in training mode")
        
        if not self.inference_mode:
            self.predictor = get_predictor(self.sam_model, use_samhq=self.use_samhq)
        
        self.baseline_logits = None

    def _calculate_center_points_numpy(self, indices, size):
        """輔助函數：計算座標 (只在 init 跑一次)"""
        patch_dim = size // 14
        rows = indices // patch_dim
        cols = indices % patch_dim
        x = cols * 14 + 7
        y = rows * 14 + 7
        return np.stack([x, y], axis=1)

    def reset(self, seed=None, options=None):
        gc.collect() 
        super().reset(seed=seed)

        data = random.choice(self.preloaded_data)
        self.current_data = data
        
        self.last_pred_mask = None

        self.current_features = data["features"][1].to(self.device).float()

        if not self.inference_mode:
            if "gt_mask" not in data:
                raise ValueError("GT Mask missing in training data!")
            self.current_gt_mask = data["gt_mask"].to(self.device)

            if "raw_image" in data:
                self.current_image = data["raw_image"]
                self.predictor.set_image(self.current_image)
            else:
                raise ValueError("Data dictionary missing 'raw_image'. Please update load_data.")
        else:
            self.current_gt_mask = None
            self.current_image = None

        self.pos_mask = torch.zeros(self.num_total_patches, dtype=torch.bool, device=self.device)
        self.neg_mask = torch.zeros(self.num_total_patches, dtype=torch.bool, device=self.device)
        self.rem_pos_mask = torch.zeros(self.num_total_patches, dtype=torch.bool, device=self.device)
        self.rem_neg_mask = torch.zeros(self.num_total_patches, dtype=torch.bool, device=self.device)

        pos_idx = data["pos"].to(self.device).long()
        neg_idx = data["neg"].to(self.device).long()

        if len(pos_idx) > self.max_points:
            perm = torch.randperm(len(pos_idx), device=self.device)[:self.max_points]
            pos_idx = pos_idx[perm]
            
        if len(neg_idx) > self.max_points:
            perm = torch.randperm(len(neg_idx), device=self.device)[:self.max_points]
            neg_idx = neg_idx[perm]

        self.pos_mask[pos_idx] = True
        self.neg_mask[neg_idx] = True
        self.neg_mask[self.pos_mask] = False
        
        self.steps = 0
        self.prev_stats = self._calculate_stats()

        if not self.inference_mode:
            self.prev_metric = self._calculate_reward_metric()
        else:
            self.prev_metric = {}
        
        return self._get_observation(), {}

    def step(self, action):
        current_pos_count = self.pos_mask.sum().item()
        current_neg_count = self.neg_mask.sum().item()

        self._execute_action_tensor(action)

        invalid_action_penalty = 0.0
        if action == 0 and current_pos_count <= self.min_pos_points:
            invalid_action_penalty = -1.0
        elif action == 1 and current_neg_count <= self.min_neg_points:
            invalid_action_penalty = -1.0
        elif action == 5 and current_pos_count >= self.max_points:
            invalid_action_penalty = -1
        elif action == 6 and current_neg_count >= self.max_points:
            invalid_action_penalty = -1

        curr_stats = self._calculate_stats()
        if not self.inference_mode:
            curr_metric = self._calculate_reward_metric()
            reward = self._compute_reward(curr_stats, self.prev_stats, curr_metric, self.prev_metric)
            reward += invalid_action_penalty
            self.prev_metric = curr_metric
        else:
            curr_metric = {}
            reward = 0.0

        self.prev_stats = curr_stats
        self.steps += 1

        terminated = False
        truncated = self.steps >= self.max_steps

        if not self.inference_mode:
            info = {
                "iou": curr_metric["boundary_iou"],
                "recall": curr_metric["recall"],
                "pos_count": curr_stats['pos_count'],
                "neg_count": curr_stats['neg_count'],
                "feat_cross": curr_stats['feat_cross']
            }
            if (terminated or truncated) and self.last_pred_mask is not None:
                mask_uint8 = (self.last_pred_mask * 255).byte()
                mask_np = mask_uint8.cpu().numpy()
                
                info["final_mask"] = mask_np
                info["prefix"] = self.current_data["prefix"]
                info["episode_steps"] = self.steps
        else:
            info = {}

        return self._get_observation(), reward, terminated, truncated, info
    
    def _get_boundary(self, mask, kernel_size=3):
        """
        利用 Dilation - Erosion 提取邊界。
        mask: (H, W) or (1, H, W) 0/1 Tensor
        """
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif mask.dim() == 3:
            mask = mask.unsqueeze(0)
            
        padding = kernel_size // 2
        dilated = F.max_pool2d(mask, kernel_size, stride=1, padding=padding)

        eroded = -F.max_pool2d(-mask, kernel_size, stride=1, padding=padding)
        boundary = dilated - eroded
        
        return boundary.squeeze()
    
    def _calculate_reward_metric(self):
        """
        完全改寫：使用 seg_main 生成 Mask
        """
        pos_indices = torch.nonzero(self.pos_mask, as_tuple=True)[0]
        neg_indices = torch.nonzero(self.neg_mask, as_tuple=True)[0]

        pos_points = []
        neg_points = []
        
        if len(pos_indices) > 0:
            p_coords = (self.all_coords[pos_indices] * self.image_size).cpu().numpy()
            pos_points = p_coords.tolist()

        if len(neg_indices) > 0:
            n_coords = (self.all_coords[neg_indices] * self.image_size).cpu().numpy()
            neg_points = n_coords.tolist()

        if len(pos_points) == 0 and len(neg_points) == 0:
            pred_mask = torch.zeros((self.image_size, self.image_size), device=self.device)
        else:
            mask_np = predict_with_predictor(
                self.predictor, 
                pos_points, 
                neg_points
            )
            
            # 4. 將結果轉回 Tensor 以計算 Reward
            # seg_main 回傳可能是 0/255 或 0/1，建議在這裡標準化
            if isinstance(mask_np, np.ndarray):
                mask_tensor = torch.from_numpy(mask_np).to(self.device).float()
            else:
                mask_tensor = mask_np.float() # 如果它已經是 tensor
            if mask_tensor.max() > 1:
                mask_tensor = mask_tensor / 255.0
            
            pred_mask = (mask_tensor > 0.5).float()

        metric = self._calculate_all_metrics(pred_mask, self.current_gt_mask)
        self.last_pred_mask = pred_mask
        
        return metric
    
    def _morphology(self, mask, kernel_size, method='dilate'):
        """
        使用 MaxPool2d 模擬 Dilation (膨脹) 與 Erosion (腐蝕)
        mask: (H, W) Float Tensor (0.0 or 1.0)
        """
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif mask.dim() == 3:
            mask = mask.unsqueeze(1)
            
        padding = kernel_size // 2
        
        if method == 'dilate':
            out = F.max_pool2d(mask, kernel_size, stride=1, padding=padding)
        elif method == 'erode':
            out = -F.max_pool2d(-mask, kernel_size, stride=1, padding=padding)
        else:
            raise ValueError(f"Unknown method: {method}")
            
        return out.squeeze()

    def _calculate_iou_torch(self, pred_mask, gt_mask):
        intersection = (pred_mask & gt_mask).sum().float()
        union = (pred_mask | gt_mask).sum().float()
        
        if union == 0: return 0.0
        return (intersection / union).item()

    def _calculate_precision_recall_torch(self, pred_mask, gt_mask):
        tp = (pred_mask & gt_mask).sum().float()
        fp = (pred_mask & ~gt_mask).sum().float()
        fn = (~pred_mask & gt_mask).sum().float()

        precision = (tp / (tp + fp)).item() if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)).item() if (tp + fn) > 0 else 0.0
        
        return precision, recall
    
    def _calculate_biou_torch(self, pred_mask, gt_mask, dilation_ratio=0.02):
        pred_float = pred_mask.float()
        gt_float = gt_mask.float()
        
        h, w = pred_mask.shape
        diagonal = math.sqrt(h**2 + w**2)
        dilation_pixels = int(diagonal * dilation_ratio)
        if dilation_pixels < 1: dilation_pixels = 1

        k_size = 2 * dilation_pixels + 1
        
        def get_boundary(mask_f):
            eroded = self._morphology(mask_f, kernel_size=3, method='erode')
            return mask_f - eroded

        gt_boundary = get_boundary(gt_float)
        pred_boundary = get_boundary(pred_float)

        gt_dilated = self._morphology(gt_boundary, kernel_size=k_size, method='dilate')
        pred_dilated = self._morphology(pred_boundary, kernel_size=k_size, method='dilate')

        gt_d_bool = gt_dilated > 0.5
        pred_d_bool = pred_dilated > 0.5
        
        intersection = (gt_d_bool & pred_d_bool).sum().float()
        union = (gt_d_bool | pred_d_bool).sum().float()
        
        if union == 0: return 0.0
        return (intersection / union).item()
    
    def _calculate_all_metrics(self, pred, gt):
        if pred.is_floating_point():
            pred_mask = pred > 0.5
        else:
            pred_mask = pred.bool()
            
        if gt.is_floating_point():
            gt_mask = gt > 0.5
        else:
            gt_mask = gt.bool()

        mask_iou = self._calculate_iou_torch(pred_mask, gt_mask)
        precision, recall = self._calculate_precision_recall_torch(pred_mask, gt_mask)
        boundary_iou = self._calculate_biou_torch(pred_mask, gt_mask)

        return {
            "mask_iou": mask_iou,
            "boundary_iou": boundary_iou,
            "precision": precision,
            "recall": recall
        }

    def _execute_action_tensor(self, action):
        pos_indices = torch.nonzero(self.pos_mask, as_tuple=True)[0]
        neg_indices = torch.nonzero(self.neg_mask, as_tuple=True)[0]
        rem_pos_indices = torch.nonzero(self.rem_pos_mask, as_tuple=True)[0]
        rem_neg_indices = torch.nonzero(self.rem_neg_mask, as_tuple=True)[0]
        
        # Action 0: Remove Pos
        if action == 0 and len(pos_indices) > self.min_pos_points:
            rand_idx = torch.randint(0, len(pos_indices), (1,), device=self.device).item()
            idx_to_remove = pos_indices[rand_idx]
            
            self.pos_mask[idx_to_remove] = False
            self.rem_pos_mask[idx_to_remove] = True
            
        # Action 1: Remove Neg
        elif action == 1 and len(neg_indices) > self.min_neg_points:
            rand_idx = torch.randint(0, len(neg_indices), (1,), device=self.device).item()
            idx_to_remove = neg_indices[rand_idx]
            
            self.neg_mask[idx_to_remove] = False
            self.rem_neg_mask[idx_to_remove] = True
            
        # Action 2: Restore Pos
        elif action == 2 and len(rem_pos_indices) > 0:
            rand_idx = torch.randint(0, len(rem_pos_indices), (1,), device=self.device).item()
            idx_to_restore = rem_pos_indices[rand_idx]
            
            self.rem_pos_mask[idx_to_restore] = False # 從歷史移除
            self.pos_mask[idx_to_restore] = True      # 加回現役
            
        # Action 3: Restore Neg
        elif action == 3 and len(rem_neg_indices) > 0:
            rand_idx = torch.randint(0, len(rem_neg_indices), (1,), device=self.device).item()
            idx_to_restore = rem_neg_indices[rand_idx]
            
            self.rem_neg_mask[idx_to_restore] = False
            self.neg_mask[idx_to_restore] = True
            
        # Action 4: Swap (Pos <-> Neg)
        elif action == 4 and len(pos_indices) > 0 and len(neg_indices) > 0:
            rand_p = torch.randint(0, len(pos_indices), (1,), device=self.device).item()
            p_idx = pos_indices[rand_p]

            rand_n = torch.randint(0, len(neg_indices), (1,), device=self.device).item()
            n_idx = neg_indices[rand_n]

            self.pos_mask[p_idx] = False
            self.neg_mask[p_idx] = True
            
            self.neg_mask[n_idx] = False
            self.pos_mask[n_idx] = True
            
        elif action == 5 and len(pos_indices) < self.max_points:
            occupied_mask = self.pos_mask | self.neg_mask
            empty_mask = ~occupied_mask
            empty_indices = torch.nonzero(empty_mask, as_tuple=True)[0]
            
            if len(empty_indices) > 0:
                rand_idx = torch.randint(0, len(empty_indices), (1,), device=self.device).item()
                idx_to_add = empty_indices[rand_idx]
                
                self.pos_mask[idx_to_add] = True
                self.rem_pos_mask[idx_to_add] = False
                self.rem_neg_mask[idx_to_add] = False
                
        # Action 6: Add Neg
        elif action == 6 and len(neg_indices) < self.max_points:
            occupied_mask = self.pos_mask | self.neg_mask
            empty_mask = ~occupied_mask
            empty_indices = torch.nonzero(empty_mask, as_tuple=True)[0]
            
            if len(empty_indices) > 0:
                rand_idx = torch.randint(0, len(empty_indices), (1,), device=self.device).item()
                idx_to_add = empty_indices[rand_idx]
                
                self.neg_mask[idx_to_add] = True
                self.rem_pos_mask[idx_to_add] = False
                self.rem_neg_mask[idx_to_add] = False

    def _calculate_stats(self):
        stats = {}
        p_feats = self.current_features[self.pos_mask]
        n_feats = self.current_features[self.neg_mask]
        p_coords = self.all_coords[self.pos_mask]
        n_coords = self.all_coords[self.neg_mask]
        
        stats['pos_count'] = len(p_feats)
        stats['neg_count'] = len(n_feats)

        def calc_mean_dist(t1, t2, is_self=False):
            if len(t1) == 0 or len(t2) == 0: return -10
            # cdist shape: (N, M)
            d = torch.cdist(t1, t2)
            
            if is_self:
                if len(t1) <= 1: 
                    return 0.0
                rows, cols = torch.triu_indices(len(t1), len(t2), offset=1)
                valid_dists = d[rows, cols]
                if len(valid_dists) == 0: 
                    return 0.0
                return valid_dists.mean().item()
            
            return d.mean().item()

        stats['feat_pos'] = calc_mean_dist(p_feats, p_feats, is_self=True)
        stats['feat_neg'] = calc_mean_dist(n_feats, n_feats, is_self=True)
        stats['feat_cross'] = calc_mean_dist(p_feats, n_feats)
        stats['phys_pos'] = calc_mean_dist(p_coords, p_coords, is_self=True)
        stats['phys_neg'] = calc_mean_dist(n_coords, n_coords, is_self=True)
        stats['phys_cross'] = calc_mean_dist(p_coords, n_coords)
        
        # # === NND Std (Positive) ===
        # if len(p_coords) > 1:
        #     d = torch.cdist(p_coords, p_coords)
        #     d.fill_diagonal_(float('inf'))
        #     min_d, _ = d.min(dim=1)
        #     stats['nnd_std_pos'] = min_d.std().item()
        #     stats['nnd_mean_pos'] = min_d.mean().item()
        # else:
        #     stats['nnd_std_pos'] = 0.0
        #     stats['nnd_mean_pos'] = 0.0

        # # === NND Std (Negative) ===
        # if len(n_coords) > 1:
        #     d_neg = torch.cdist(n_coords, n_coords)
        #     d_neg.fill_diagonal_(float('inf'))
        #     min_d_neg, _ = d_neg.min(dim=1)
        #     stats['nnd_std_neg'] = min_d_neg.std().item()
        #     stats['nnd_mean_neg'] = min_d_neg.mean().item()
        # else:
        #     stats['nnd_std_neg'] = 0.0 
        #     stats['nnd_mean_neg'] = 0.0
            
        return stats

    def _get_observation(self):
        # pos_grid_map = torch.zeros(self.grid_size * self.grid_size, device=self.device, dtype=torch.float32)
        # pos_indices = self.grid_indices_flat[self.pos_mask]
        
        # if len(pos_indices) > 0:
        #     ones = torch.ones_like(pos_indices, dtype=torch.float32)
        #     pos_grid_map.index_add_(0, pos_indices, ones)
        #     pos_grid_map /= len(pos_indices)

        # neg_grid_map = torch.zeros(self.grid_size * self.grid_size, device=self.device, dtype=torch.float32)
        # neg_indices = self.grid_indices_flat[self.neg_mask]
        
        # if len(neg_indices) > 0:
        #     ones = torch.ones_like(neg_indices, dtype=torch.float32)
        #     neg_grid_map.index_add_(0, neg_indices, ones)
        #     neg_grid_map /= len(neg_indices)
            
        
        s = self.prev_stats
        base_obs = torch.tensor([
            s['feat_pos'], s['feat_neg'], s['feat_cross'],
            s['phys_pos'], s['phys_neg'], s['phys_cross'],
            s['pos_count'] / self.num_total_patches, # Normalize
            s['neg_count'] / self.num_total_patches, # Normalize
            # s['nnd_std_pos'],  # 正樣本分佈均勻度 (標準差)
            # s['nnd_mean_pos'], # 正樣本疏密程度 (平均距離)
            # s['nnd_std_neg'],  # 負樣本分佈均勻度
            # s['nnd_mean_neg']  # 負樣本疏密程度
        ], device=self.device, dtype=torch.float32)
        
        p_feats = self.current_features[self.pos_mask] # Shape: (N_pos, feat_dim)
        n_feats = self.current_features[self.neg_mask] # Shape: (N_neg, feat_dim)

        if len(p_feats) > 0:
            p_feat_mean = p_feats.mean(dim=0)
        else:
            p_feat_mean = torch.zeros(self.feat_dim, device=self.device)

        if len(n_feats) > 0:
            n_feat_mean = n_feats.mean(dim=0)
        else:
            n_feat_mean = torch.zeros(self.feat_dim, device=self.device)

        # final_obs = torch.cat([base_obs, pos_grid_map, neg_grid_map, p_feat_mean, n_feat_mean])
        final_obs = torch.cat([base_obs, p_feat_mean, n_feat_mean])

        return final_obs.cpu().numpy()

    def _compute_reward(self, curr, prev, curr_metric, prev_metric):
        """計算 Reward"""
        reward = 0.0        
        # # 1. 均勻度獎勵 (NND Std 越小越好)
        # scale_std = 500.0
        # if curr['nnd_std_pos'] < prev['nnd_std_pos']:
        #     reward += scale_std * (prev['nnd_std_pos'] - curr['nnd_std_pos'])
        # else:
        #     reward -= scale_std * (curr['nnd_std_pos'] - prev['nnd_std_pos'])

        # if curr['nnd_std_neg'] < prev['nnd_std_neg']:
        #     reward += scale_std * (prev['nnd_std_neg'] - curr['nnd_std_neg'])
        # else:
        #     reward -= scale_std * (curr['nnd_std_neg'] - prev['nnd_std_neg'])
            
        # # 2. 分散度獎勵 (NND Mean 越大越好)
        # scale_mean = 100.0
        # if curr['nnd_mean_pos'] > prev['nnd_mean_pos']:
        #     reward += scale_mean * (curr['nnd_mean_pos'] - prev['nnd_mean_pos'])
        # else:
        #     reward -= scale_mean * (prev['nnd_mean_pos'] - curr['nnd_mean_pos'])

        # if curr['nnd_mean_neg'] > prev['nnd_mean_neg']:
        #     reward += scale_mean * (curr['nnd_mean_neg'] - prev['nnd_mean_neg'])
        # else:
        #     reward -= scale_mean * (prev['nnd_mean_neg'] - curr['nnd_mean_neg'])
            
        # 3. 特徵差異獎勵 (Feature Cross 越大越好)
        if curr['feat_cross'] > prev['feat_cross']:
            reward += 5.0 * (curr['feat_cross'] - prev['feat_cross'])
        else:
            reward -= 5.0 * (prev['feat_cross'] - curr['feat_cross'])

        if curr['phys_pos'] > prev['phys_pos']:
            reward += 5 * (curr['phys_pos'] - prev['phys_pos'])
        else:
            reward -= 5 * (prev['phys_pos'] - curr['phys_pos'])

        if curr['phys_neg'] > prev['phys_neg']:
            reward += 5 * (curr['phys_neg'] - prev['phys_neg'])
        else:
            reward -= 5 * (prev['phys_neg'] - curr['phys_neg'])

        if self.current_gt_mask is not None:
            pos_indices = torch.nonzero(self.pos_mask, as_tuple=True)[0]
            neg_indices = torch.nonzero(self.neg_mask, as_tuple=True)[0]

            pos_px = (self.all_coords[pos_indices] * self.image_size).long()
            neg_px = (self.all_coords[neg_indices] * self.image_size).long()

            pos_px = torch.clamp(pos_px, 0, self.image_size - 1)
            neg_px = torch.clamp(neg_px, 0, self.image_size - 1)

            gt_at_pos = self.current_gt_mask[pos_px[:, 1], pos_px[:, 0]]
            gt_at_neg = self.current_gt_mask[neg_px[:, 1], neg_px[:, 0]]

            pos_hits = gt_at_pos.sum().item()
            neg_hits = (1 - gt_at_neg).sum().item()

            pos_misses = len(pos_indices) - pos_hits
            neg_misses = len(neg_indices) - neg_hits

            click_reward = (pos_hits + neg_hits) * 0.5 - (pos_misses + neg_misses) * 0.5
            reward += click_reward

        reward += 500 * (curr_metric["boundary_iou"] - prev_metric["boundary_iou"])
        # reward += 5000 * (curr_metric["recall"] - 0.88)

        reward = math.tanh(reward) * 10.0
            
        return reward