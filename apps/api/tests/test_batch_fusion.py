"""12-view reconstruction batch alignment verification without model downloads."""
import numpy as np
import pytest

from app.batch_fusion import (
    AlignmentError, align_batch, overlapping_batches, robust_similarity,
    similarity, transform,
)


@pytest.mark.parametrize("count", [1,2,4,5,6,10,12,16])
def test_windows_cover_all_photos_with_two_shared_views(count):
    batches=overlapping_batches(count)
    assert sorted(set().union(*(set(x) for x in batches)))==list(range(count))
    assert max(len(x) for x in batches)<=4
    for prev,following in zip(batches,batches[1:]):
        assert len(set(prev)&set(following))>=2


def test_robust_similarity_recovers_known_3d_transform_and_outliers():
    rng=np.random.default_rng(18)
    a=rng.normal(size=(1200,3))
    U,_,V=np.linalg.svd(rng.normal(size=(3,3)))
    rotation=U@V
    if np.linalg.det(rotation)<0:rotation[:,0]*=-1
    target=a@rotation*1.7+np.array([4.,-2.5,1.])
    noisy=target+rng.normal(0,.012,size=target.shape)
    noisy[:230]+=rng.normal(0,3,size=(230,3))
    fit,stats=robust_similarity(a,noisy)
    assert stats["inlier_fraction"]>.70
    assert stats["relative_alignment_rmse"]<.02
    assert np.median(np.linalg.norm(transform(a,fit)-target,axis=1))<.03


def test_two_shared_photos_align_next_window_without_duplicate_views():
    rng=np.random.default_rng(37)
    previous={2:rng.normal(size=(700,3)),3:rng.normal(size=(700,3))}
    shift=np.array([4.,-2.,1.])
    current={2:(previous[2]-shift)/1.3,3:(previous[3]-shift)/1.3,
             4:rng.normal(size=(700,3)),5:rng.normal(size=(700,3))}
    aligned,stats=align_batch(current,previous)
    assert stats["matched_points"]>1200
    assert np.max(np.abs(aligned[2]-previous[2]))<.0001
    assert np.median(np.linalg.norm(aligned[3]-previous[3],axis=1))<.0001


def test_incompatible_pose_groups_fail_instead_of_fake_global_geometry():
    rng=np.random.default_rng(33)
    a=rng.normal(size=(1000,3))
    b=rng.normal(size=(1000,3))
    with pytest.raises(AlignmentError):
        robust_similarity(a,b)
    with pytest.raises(AlignmentError):
        align_batch({2:a},{2:b})
