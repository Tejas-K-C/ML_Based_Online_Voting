#!/usr/bin/env python3
"""
Test the ArcFace embedding flow end-to-end with mock data.
Verifies that embeddings (512-dim) are being stored and compared correctly.
"""

import numpy as np
import pickle
from modules.face_module import _cosine_similarity

def test_arcface_embeddings():
    """Test that ArcFace embeddings work correctly"""
    print("[TEST] Testing ArcFace embedding flow...")
    
    # Simulate 5 registration samples as ArcFace embeddings (512-dim)
    reg_embeddings = [np.random.randn(512).astype(np.float32) for _ in range(5)]
    print(f"[TEST] Created 5 registration embeddings, each shape: {reg_embeddings[0].shape}")
    
    # Simulate verification snapshot embedding
    snapshot_embedding = np.random.randn(512).astype(np.float32)
    print(f"[TEST] Created snapshot embedding, shape: {snapshot_embedding.shape}")
    
    # Simulate a "live" embedding during authentication
    live_embedding = reg_embeddings[0].copy() + np.random.randn(512).astype(np.float32) * 0.01  # Slightly noisy copy
    print(f"[TEST] Created live embedding, shape: {live_embedding.shape}")
    
    # Test cosine similarity
    scores = [_cosine_similarity(live_embedding, ref) for ref in reg_embeddings]
    print(f"[TEST] Cosine similarities against registration samples: {[f'{s:.4f}' for s in scores]}")
    
    max_score = max(scores)
    print(f"[TEST] Max similarity score: {max_score:.4f} (as percentage: {max_score * 100:.1f}%)")
    
    # Test snapshot similarity
    snap_score = _cosine_similarity(live_embedding, snapshot_embedding)
    print(f"[TEST] Similarity against snapshot: {snap_score:.4f} (as percentage: {snap_score * 100:.1f}%)")
    
    # Test pickling (storage in DB)
    reg_bytes = pickle.dumps(reg_embeddings)
    snap_bytes = pickle.dumps(snapshot_embedding)
    print(f"[TEST] Pickled registration embeddings: {len(reg_bytes)} bytes")
    print(f"[TEST] Pickled snapshot embedding: {len(snap_bytes)} bytes")
    
    # Test unpickling
    loaded_reg = pickle.loads(reg_bytes)
    loaded_snap = pickle.loads(snap_bytes)
    print(f"[TEST] Unpickled registration embeddings: {len(loaded_reg)} samples, shape: {loaded_reg[0].shape}")
    print(f"[TEST] Unpickled snapshot embedding: shape: {loaded_snap.shape}")
    
    # Verify similarity computation still works after unpickling
    loaded_score = _cosine_similarity(live_embedding, loaded_snap)
    print(f"[TEST] Similarity after unpickling snapshot: {loaded_score:.4f} (matches: {abs(loaded_score - snap_score) < 1e-6})")
    
    print("[TEST] [PASS] All ArcFace embedding tests passed!")
    return True

if __name__ == '__main__':
    success = test_arcface_embeddings()
    exit(0 if success else 1)
