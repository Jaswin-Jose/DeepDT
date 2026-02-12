"""
Dataset loader for DeepDT denoising
Supports loading point cloud pairs (noisy/clean) for training and testing
"""

import os
import numpy as np
import open3d as o3d
import torch
from torch.utils.data import Dataset
from DeepDT_data import ScanData, create_full_data


def random_rotation_matrix():
    """Generate a random 3D rotation matrix (uniform over SO(3))."""
    # QR decomposition of random matrix gives uniform rotation
    z = np.random.randn(3, 3)
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    q *= ph
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q.astype(np.float32)


def augment_point_clouds(noisy_pts, clean_pts, normals):
    """Apply consistent random augmentation to noisy, clean, and normals.
    Returns augmented numpy arrays."""
    # 1) Random rotation
    R = random_rotation_matrix()
    noisy_pts = noisy_pts @ R.T
    clean_pts = clean_pts @ R.T
    normals = normals @ R.T

    # 2) Random uniform scaling [0.8, 1.2]
    scale = np.random.uniform(0.8, 1.2)
    noisy_pts *= scale
    clean_pts *= scale

    # 3) Random translation [-0.1, 0.1]
    shift = np.random.uniform(-0.1, 0.1, size=(1, 3)).astype(np.float32)
    noisy_pts += shift
    clean_pts += shift

    return noisy_pts, clean_pts, normals


class DTUDelDataset(Dataset):
    """
    Dataset for loading denoising point cloud pairs
    Compatible with DeepDT training pipeline
    """
    
    def __init__(self, cfg, split='train'):
        """
        Args:
            cfg: Configuration dictionary
            split: 'train' or 'test'
        """
        self.cfg = cfg
        self.split = split
        self.augment = (split == 'train')  # augment only during training
        self.data_dir = os.path.join(cfg['data_dir'], split)
        
        # Get all sample directories
        self.samples = self._load_sample_list()
        
        print(f"Loaded {len(self.samples)} samples for {split}")
    
    def _load_sample_list(self):
        """Get list of all sample directories"""
        samples = []
        
        if not os.path.exists(self.data_dir):
            print(f"Warning: Data directory not found: {self.data_dir}")
            print("Please run prepare_shapenet_data.py to generate training data")
            return samples
        
        for sample_name in sorted(os.listdir(self.data_dir)):
            sample_path = os.path.join(self.data_dir, sample_name)
            
            if not os.path.isdir(sample_path):
                continue
            
            # Check if required files exist
            noisy_path = os.path.join(sample_path, 'noisy_points.ply')
            clean_path = os.path.join(sample_path, 'clean_points.ply')
            
            if os.path.exists(noisy_path) and os.path.exists(clean_path):
                samples.append({
                    'name': sample_name,
                    'noisy_path': noisy_path,
                    'clean_path': clean_path,
                })
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """Load a single sample"""
        sample_info = self.samples[idx]
        
        # Create ScanData object
        scan = ScanData()
        scan.scan_name = sample_info['name']
        
        # Load point clouds
        try:
            scan.noisy_pc = o3d.io.read_point_cloud(sample_info['noisy_path'])
            scan.clean_pc = o3d.io.read_point_cloud(sample_info['clean_path'])
            
            # Check if normals exist, estimate if not
            if not scan.noisy_pc.has_normals():
                scan.noisy_pc.estimate_normals(
                    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
                )
                scan.noisy_pc.orient_normals_consistent_tangent_plane(30)
            
            if not scan.clean_pc.has_normals():
                scan.clean_pc.normals = scan.noisy_pc.normals  # Use same normals
            
        except Exception as e:
            print(f"Error loading sample {sample_info['name']}: {e}")
            # Return a dummy sample with normals
            scan.noisy_pc = o3d.geometry.PointCloud()
            scan.clean_pc = o3d.geometry.PointCloud()
            dummy_pts = np.random.randn(100, 3).astype(np.float64)
            dummy_normals = np.zeros((100, 3), dtype=np.float64)
            dummy_normals[:, 2] = 1.0
            scan.noisy_pc.points = o3d.utility.Vector3dVector(dummy_pts)
            scan.noisy_pc.normals = o3d.utility.Vector3dVector(dummy_normals)
            scan.clean_pc.points = o3d.utility.Vector3dVector(dummy_pts)
            scan.clean_pc.normals = o3d.utility.Vector3dVector(dummy_normals)
        
        # Convert to DeepDT_Data format
        # Apply augmentation for training
        if self.augment:
            noisy_pts = np.asarray(scan.noisy_pc.points).astype(np.float32)
            clean_pts = np.asarray(scan.clean_pc.points).astype(np.float32)
            normals = np.asarray(scan.noisy_pc.normals).astype(np.float32)

            noisy_pts, clean_pts, normals = augment_point_clouds(
                noisy_pts, clean_pts, normals
            )

            scan.noisy_pc.points = o3d.utility.Vector3dVector(noisy_pts)
            scan.clean_pc.points = o3d.utility.Vector3dVector(clean_pts)
            scan.noisy_pc.normals = o3d.utility.Vector3dVector(normals)
            scan.clean_pc.normals = o3d.utility.Vector3dVector(normals)

        data = create_full_data(scan, self.cfg)
        
        return data


class ShapeNetDenoisingDataset(DTUDelDataset):
    """
    Alias for better naming - ShapeNet specific denoising dataset
    Uses same implementation as DTUDelDataset
    """
    pass


def get_dataloaders(cfg):
    """
    Create train and test dataloaders
    
    Args:
        cfg: Configuration dictionary
        
    Returns:
        train_loader, test_loader
    """
    from DeepDT_dataloader import DataListLoader
    
    # Create datasets
    train_dataset = DTUDelDataset(cfg, split='train')
    test_dataset = DTUDelDataset(cfg, split='test')
    
    # Create dataloaders
    train_loader = DataListLoader(
        train_dataset,
        batch_size=cfg['batch_size'],
        num_workers=cfg.get('num_workers', 4),
        shuffle=True
    )
    
    test_loader = DataListLoader(
        test_dataset,
        batch_size=cfg.get('test_batch_size', cfg['batch_size']),
        num_workers=cfg.get('num_workers', 4),
        shuffle=False
    )
    
    return train_loader, test_loader
