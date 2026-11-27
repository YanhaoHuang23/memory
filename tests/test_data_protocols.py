import numpy as np
from scipy.io import savemat

from dreamer_online_loso import make_sequences_by_trial
from seed_family_trainer import load_seed_family_feature_file
from seedvig_experiment import make_sequences, normalize_by_train


def test_trial_windows_do_not_cross_trial_boundary():
    x = np.arange(12, dtype=np.float32).reshape(12, 1, 1)
    y = np.zeros(12, dtype=np.int64)
    trial_ids = np.repeat([0, 1], 6)
    sequences, labels = make_sequences_by_trial(x, y, trial_ids, seq_len=4, stride=2)
    assert len(labels) == 4
    for sequence in sequences:
        assert len(set(trial_ids[sequence[:, 0, 0].astype(int)])) == 1


def test_temporal_windows_stay_inside_disjoint_sample_intervals():
    x = np.arange(100, dtype=np.float32).reshape(100, 1, 1)
    y = np.linspace(0, 1, 100)
    used_samples = []
    for lower, upper in [(0, 60), (60, 80), (80, 100)]:
        sequences, labels, starts = make_sequences(
            x, y, seq_len=12, stride=5, mode='regression', threshold=0.5,
            index_start=lower, index_end=upper,
        )
        assert len(sequences) == len(labels) > 0
        assert (starts >= lower).all() and (starts + 12 <= upper).all()
        used_samples.append(set(int(value) for value in sequences.ravel()))
    assert not used_samples[0] & used_samples[1]
    assert not used_samples[0] & used_samples[2]
    assert not used_samples[1] & used_samples[2]


def test_normalization_does_not_fit_validation_or_test():
    train = np.array([0., 2.], dtype=np.float32).reshape(2, 1, 1, 1)
    test = np.full((2, 1, 1, 1), 101., dtype=np.float32)
    train_norm, test_norm = normalize_by_train(train, test)
    np.testing.assert_allclose(train_norm.ravel(), [-1., 1.])
    np.testing.assert_allclose(test_norm.ravel(), [100., 100.])


def test_seed_loader_accepts_both_sample_axis_layouts(tmp_path):
    x = np.arange(60, dtype=np.float32).reshape(10, 2, 3)
    for name, features in [('ncf', x), ('cnf', x.transpose(1, 0, 2))]:
        path = tmp_path / f'{name}.mat'
        savemat(path, {'DE': features, 'label': np.repeat([-1, 1], 5)})
        actual, labels = load_seed_family_feature_file(str(path), 'SEED')
        np.testing.assert_array_equal(actual, x)
        np.testing.assert_array_equal(labels, np.repeat([0, 2], 5))
