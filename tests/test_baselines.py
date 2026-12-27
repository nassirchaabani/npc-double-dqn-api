from src.compare_baselines import evaluate_policy, random_policy, shortest_path_policy


def test_random_baseline_is_reproducible():
    first = evaluate_policy(random_policy(seed=7), episodes=10)
    second = evaluate_policy(random_policy(seed=7), episodes=10)
    assert first == second
    assert 0.0 <= first["success_rate"] <= 1.0


def test_every_episode_has_one_outcome():
    result = evaluate_policy(random_policy(seed=7), episodes=50)
    total = result["success_rate"] + result["collision_rate"] + result["timeout_rate"]
    assert abs(total - 1.0) < 1e-9


def test_shortest_path_always_succeeds():
    result = evaluate_policy(shortest_path_policy, episodes=200)
    assert result["success_rate"] == 1.0
