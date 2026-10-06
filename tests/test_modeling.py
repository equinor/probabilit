import math

import numpy as np
import pytest
import scipy as sp

from probabilit.distributions import Triangular, TruncatedNormal
from probabilit.modeling import (
    All,
    Constant,
    CumulativeDistribution,
    DiscreteDistribution,
    Distribution,
    EmpiricalDistribution,
    Equal,
    Exp,
    Floor,
    Log,
    Max,
    Min,
    MultivariateDistribution,
    NoOp,
    scalar_transform,
)


class TestModelingExamples:
    def test_die_problem(self):
        """If we throw 2 die, what is the probability that each one ends up
        with the same number?
        """

        die1 = Floor(1 + Distribution("uniform") * 6)
        die2 = Floor(1 + Distribution("uniform") * 6)
        equal = Equal(die1, die2)

        samples = equal.sample(999, random_state=42)

        np.testing.assert_allclose(samples.mean(), 1 / 6, atol=0.001)

    def test_estimating_pi(self):
        """Consider the unit square [0, 1]^2. The area of the square is 1.
        The area of a quarter circle is pi * r^2 / 4 = pi / 4.
        So the fraction (quarter circle area) / (total area) = pi / 4.

        Use this to estimate pi.
        """

        x = Distribution("uniform")
        y = Distribution("uniform")
        inside = x**2 + y**2 < 1
        pi_estimate = 4 * inside

        samples = pi_estimate.sample(9999, random_state=42)
        np.testing.assert_allclose(samples.mean(), np.pi, atol=0.01)

    def test_broken_stick_problem(self):
        """Consider a stick of length 1. Pick two points uniformly at random on
        the stick, and break the stick at those points. What is the probability
        that the three segments obtained in this way form a triangle?

        Of course this is the probability that no one of the short sticks is
        longer than 1/2. This probability turns out to be 1/4.

        https://sites.math.duke.edu/education/webfeatsII/gdrive/Team%20D/project/brokenstick.htm
        https://mathoverflow.net/questions/2014/if-you-break-a-stick-at-two-points-chosen-uniformly-the-probability-the-three-r
        """

        # Cuts along the stick
        cut1 = Distribution("uniform", loc=0, scale=1)
        cut2 = Distribution("uniform", loc=0, scale=1)

        # The lengths
        length1 = Min(cut1, cut2)
        length2 = Max(cut1, cut2) - Min(cut1, cut2)
        length3 = 1 - Max(cut1, cut2)

        # No one of the short sticks is longer than 1/2 <=> all are shorter
        prob = All(length1 < 1 / 2, length2 < 1 / 2, length3 < 1 / 2)

        samples = prob.sample(9999, random_state=42)
        np.testing.assert_allclose(samples.mean(), 1 / 4, atol=0.01)

    def test_mutual_fund_problem(self):
        """Suppose you save 1200 units of money per year and that the yearly
        interest rate has a   distribution `N(1.11, 0.15)`.
        How much money will you have over a 20 year horizon?

        From: https://curvo.eu/backtest/en/market-index/sp-500?currency=eur
        In the last 33 years, the S&P 500 index (in EUR) had a compound annual
        growth rate of 10.83%, a standard deviation of 15.32%,
        and a Sharpe ratio of 0.66.
        """

        saved_per_year = 1200
        returns = 0
        for _year in range(20):
            interest = Distribution("norm", loc=1.11, scale=0.15)
            returns = returns * interest + saved_per_year
        samples = returns.sample(999, random_state=42)

        # Regression test essentially
        np.testing.assert_allclose(samples.mean(), 76630.897017, rtol=1e-4)
        np.testing.assert_allclose(samples.std(), 34507.634828, rtol=1e-4)

    def test_total_person_hours(self):
        """Based on Example 19.2 from Risk Analysis: A Quantitative Guide, 3rd
        Edition by David Vose.

        Estimate the number of person-hours requires to rivet 562 plates of a
        ship's hull. The quickest anyone has ever riveted a single plate is 3h
        45min, while the worst time recorded is 5h 30min.
        Most likely value is estimated to be 4h 15min.
        What is the total person-hours?

        Naively, we could model the problem as:
        total_person_hours = 562 * Triangular(3.75, 4.25, 5.5),
        but note that the triangular distribution here models the uncertainty
        of an individual plate, but we are using it as if it were the
        distribution of the average time for 562 plates.

        A straight forward approach that gives the correct answer is to add 562
        triangular distributions.
        """

        rng = np.random.default_rng(42)
        num_rivets = 562
        total_person_hours = 0

        for _i in range(num_rivets):
            total_person_hours += Triangular(
                low=3.75, mode=4.25, high=5.5, low_perc=0, high_perc=1.0
            )

        num_samples = 1000
        res_total_person_hours = total_person_hours.sample(
            num_samples, random_state=rng
        )

        # The mean and standard deviation of a
        # Triangular(3.75, 4.25, 5.5) are 4.5 and 0.368,
        # so by the Central Limit Theoreom we have that
        # total_person_hours
        # = Normal(4.5 * 562, 0.368 * sqrt(562))
        # = Normal(2529, 8.724)
        expected_mean = 4.5 * num_rivets
        expected_std = 0.368 * np.sqrt(num_rivets)

        sample_mean = np.mean(res_total_person_hours)
        sample_std = np.std(res_total_person_hours, ddof=1)

        # Within 2% of theoretical values
        np.testing.assert_allclose(sample_mean, expected_mean, rtol=0.02)
        np.testing.assert_allclose(sample_std, expected_std, rtol=0.02)

    def test_conditional_if_statement(self):
        """Suppose mens height has distribution N(176, 7.1).
        What is the distribution of the difference between height of two men?
        Caveat: there is a 10% chance that the two men are identical twins,
        and in that case their height should be perfectly equal.
        """

        # Height of two random men
        height1 = Distribution("norm", loc=176, scale=7.1)
        height2 = Distribution("norm", loc=176, scale=7.1)

        # If they are twins, their height should be perfectly correlated
        is_twin = Distribution("bernoulli", p=0.1)

        # height2 = IF(is_twin, height1, height2)
        height2 = is_twin * height1 + (1 - is_twin) * height2

        # This is the answer to the question
        (abs(height2 - height1)).sample(999, random_state=42)

        # At least one of the realizations should be identical
        assert np.any(np.isclose(height1.samples_, height2.samples_))

    def test_fault_controlled_owc_correlation(self):
        """
        Test that oil-water contact (OWC) correlation between segments
        depends on fault state in geological modeling.

        When fault is open (leaking): Seg2 should have same contact as Seg1
        When fault is closed: Seg2 should follow independent distribution (1950-2000m)
        """
        # Setup
        rng = np.random.default_rng(42)
        n_samples = 100

        # Seg1: OWC = 2000 +/- 5 m (observed segment)
        owc1 = Distribution("uniform", loc=1995, scale=10)

        # Fault state: 30% probability of being open (leaking)
        fault_is_open = Distribution("bernoulli", p=0.3)

        # Seg2: Conditional OWC based on fault state
        # If fault open: same as Seg1
        # If fault closed: independent uniform distribution 1950-2000m
        owc2 = fault_is_open * owc1 + (1 - fault_is_open) * Distribution(
            "uniform", loc=1950, scale=50
        )

        # Generate samples
        owc2_samples = owc2.sample(n_samples, random_state=rng)

        # Get individual component samples for verification
        owc1_samples = owc1.samples_
        fault_samples = fault_is_open.samples_.astype(bool)
        owc2_samples = owc2.samples_

        # Verify fault-controlled correlation
        for i in range(n_samples):
            if fault_samples[i]:  # Fault is open (leaking)
                assert np.isclose(owc2_samples[i], owc1_samples[i], rtol=1e-10), (
                    f"Sample {i}: When fault is open, Seg2 OWC ({owc2_samples[i]:.2f}) "
                    f"should equal Seg1 OWC ({owc1_samples[i]:.2f})"
                )
            else:  # Fault is closed
                assert 1950 <= owc2_samples[i] <= 2000, (
                    f"Sample {i}: "
                    f"When fault is closed, Seg2 OWC ({owc2_samples[i]:.2f}) "
                    f"should be in independent range [1950-2000m]"
                )

        # Additional statistical checks
        open_fault_count = np.sum(fault_samples)
        closed_fault_count = n_samples - open_fault_count

        # Verify we have reasonable sample sizes for both scenarios
        assert open_fault_count > 0, "Should have some samples with open fault"
        assert closed_fault_count > 0, "Should have some samples with closed fault"

    def test_stopping_distance_problem(self):
        """A car is driving at a speed of 100 km / hour. Suddenly it has to slam
        the breaks. What is the breaking distance of the car?

        The main uncertainty is the speed and the coefficient of friction.
        For fun we can also account for some variation in the gravitational
        constant g, since it depends on altitude and where on earth we are.
        """

        # The kinetic energy is E = 1/2 m v^2
        # The breaking for has to stop this energy
        # Energy = force x distance
        # 1/2 m v^2 = (mu g m) x distance
        # distance = v^2 / (2 mu g)

        # Around 3% relative error, but on multiplicative scale
        velocity_kmh = Exp(Distribution("norm", 0, 0.03)) * 100
        velocity_ms = velocity_kmh / 3.6  # Convert to meters per second
        g = Distribution("norm", loc=9.8220, scale=0.0020)

        # On dry concrete/asphalt, around 0.7 is reasonable
        # https://en.wikibooks.org/wiki/Physics_Study_Guide/Frictional_coefficients
        mu_dry = Distribution("norm", loc=0.7, scale=0.02)
        distance_dry = velocity_ms**2 / (2 * mu_dry * g)

        # Sample and create a simple regression/snapshot test
        samples = distance_dry.sample(999, random_state=42, method="lhs")
        np.testing.assert_allclose(np.mean(samples), 56.261536, rtol=1e-4)
        np.testing.assert_allclose(np.std(samples), 3.753207, rtol=1e-4)

        # On wet concrete mu=0.58, but on wet asphalt mu = 0.53.
        # Here we model a 50/50 chance of being on either (mixture distribution)
        # and a sigma of 0.02 either way.
        is_concrete = Distribution("bernoulli", p=0.5)
        mu_wet = Distribution("norm", loc=0.53, scale=0.02) + 0.05 * is_concrete
        distance_wet = velocity_ms**2 / (2 * mu_wet * g)

        # Sample and create a simple regression/snapshot test
        samples = distance_wet.sample(999, random_state=42, method="lhs")
        np.testing.assert_allclose(np.mean(samples), 71.138801, rtol=1e-4)
        np.testing.assert_allclose(np.std(samples), 5.91761, rtol=1e-4)


def test_copying():
    # Create a graph
    mu = Distribution("norm", loc=0, scale=1)
    a = Distribution("norm", loc=mu, scale=Constant(0.5))

    # Create a copy
    a2 = a.copy()

    # The copy is not the same object
    assert a2 is not a

    # However, the IDs match and they are equal
    assert a2 == a
    assert a2._id == a._id

    # The same holds for parents - they are copied
    assert a2.kwargs["loc"] is not a.kwargs["loc"]

    a.sample()
    assert hasattr(a, "samples_")
    assert not hasattr(a2, "samples_")

    # Now create a copy and ensure samples are copied too
    a3 = a.copy()
    assert hasattr(a3, "samples_")
    assert a3.samples_ is not a.samples_


@pytest.mark.parametrize(
    "node",
    [
        EmpiricalDistribution([1, 2, 3]),
        CumulativeDistribution([0, 0.5, 1], [1, 2, 3]),
        DiscreteDistribution(["A", "B", "C"]),
        next(MultivariateDistribution("dirichlet", alpha=[1, 2])),
    ],
)
def test_copying_distribution_nodes(node):
    node.sample(20, random_state=42)
    original_samples = {ancestor: ancestor.samples_.copy() for ancestor in node.nodes()}

    copied = node.copy()
    np.testing.assert_array_equal(
        copied.sample(20, random_state=42), original_samples[node]
    )
    copied.sample(20, random_state=0)

    for ancestor, samples in original_samples.items():
        np.testing.assert_array_equal(ancestor.samples_, samples)


def test_copying_deep_graph():
    node = Constant(1)
    for _ in range(1000):
        node = node + 1

    np.testing.assert_array_equal(node.copy().sample(), [1001])


def test_reused_subexpressions_are_traversed_once():
    x = Distribution("norm")
    for _ in range(20):
        x = x + x  # doubles the number of paths to every ancestor
    num_nodes = len(list(x.nodes()))
    assert num_nodes == 21


def test_constant_arithmetic():
    # Test that converstion with int works
    two = Constant(2)
    result = two + 2
    np.testing.assert_allclose(result.sample(), 4)

    # Test that subtraction works both ways
    two = Constant(2)
    five = Constant(5)
    result1 = five - two
    result2 = 5 - two
    result3 = five - two
    np.testing.assert_allclose(result1.sample(), result2.sample())
    np.testing.assert_allclose(result1.sample(), result2.sample())
    np.testing.assert_allclose(result1.sample(), result3.sample())
    np.testing.assert_allclose(result1.sample(), 5 - 2)

    # Test that divison works both ways
    two = Constant(2)
    five = Constant(5)
    result1 = five / two
    result2 = 5 / two
    result3 = five / two
    np.testing.assert_allclose(result1.sample(), result2.sample())
    np.testing.assert_allclose(result1.sample(), result2.sample())
    np.testing.assert_allclose(result1.sample(), result3.sample())
    np.testing.assert_allclose(result1.sample(), 5 / 2)

    # Test absolute value and negation
    result = abs(-two)
    np.testing.assert_allclose(result.sample(), 2)

    # Test powers
    result = five**two
    np.testing.assert_allclose(result.sample(), 5**2)


@pytest.mark.parametrize("args", [(), (1,), (1, 2, 3)])
def test_binary_transforms_require_two_operands(args):
    with pytest.raises(TypeError):
        Equal(*args)


def test_scalar_transform_requires_a_node_argument():
    function = scalar_transform(lambda x: x)
    with pytest.raises(ValueError, match="node"):
        function(1)


def test_constant_expressions():
    # Test a few longer expressions
    two = Constant(2)
    five = Constant(5)
    result = two + two - five**2 + abs(-five)
    np.testing.assert_allclose(result.sample(), 2 + 2 - 5**2 + abs(-5))

    result = two / five - two**3 + Exp(5)
    np.testing.assert_allclose(result.sample(), 2 / 5 - 2**3 + np.exp(5))

    result = 1 / five - (Log(5) + Exp(Log(10)))
    np.testing.assert_allclose(result.sample(), 1 / 5 - (np.log(5) + 10))


def test_single_expression():
    # A graph with a single node is an edge-case
    samples = Constant(2).sample()
    np.testing.assert_allclose(samples, 2)


def test_constant_idempotent():
    for a in [-1, 0.0, 1.3, 3]:
        assert Constant(Constant(a)).value == Constant(a).value


def test_that_an_empirical_distribution_can_be_a_parameter():
    location = EmpiricalDistribution(data=[1, 2, 3, 3, 3, 3])
    result = Distribution("norm", loc=location, scale=1)
    (result**2).sample(99, random_state=42)


@pytest.mark.parametrize(
    ("probabilities", "expected"),
    [
        pytest.param([0.33333] * 3, 3, id="sum-below-one"),
        pytest.param([0.5, 0.5, 0.0], 2, id="zero-probability-last"),
    ],
)
def test_discrete_distribution_top_quantiles(probabilities, expected):
    distr = DiscreteDistribution([1, 2, 3], probabilities=probabilities)
    samples = distr.sample_from_quantiles(np.array([[0.999995], [1.0]]))
    np.testing.assert_array_equal(samples, [expected, expected])


@pytest.mark.parametrize(
    "probabilities",
    [
        pytest.param([0.99999, 1e-10], id="rare-last-value"),
        pytest.param([0.5, 0.500005, 0.000004], id="sum-above-one"),
        pytest.param(
            np.array([1 - 2**-11, 2**-12, 2**-12], dtype=np.float16), id="float16"
        ),
    ],
)
def test_discrete_distribution_normalizes_probabilities(probabilities):
    n = 10**6
    quantiles = (np.arange(n) + 0.5) / n
    distr = DiscreteDistribution(range(len(probabilities)), probabilities)
    samples = distr.sample_from_quantiles(quantiles[:, np.newaxis])
    frequencies = np.bincount(samples, minlength=len(probabilities)) / n
    expected = np.divide(probabilities, np.sum(probabilities))
    np.testing.assert_allclose(frequencies, expected, atol=1 / n)


def test_that_distribution_params_with_transforms():
    # Plain old numbers work as arguments without raising any errors
    loc = 2
    samples1 = Distribution("norm", loc=loc).sample(99, random_state=0)

    # The same number wrapped in constant
    loc = Constant(2)
    samples2 = Distribution("norm", loc=loc).sample(99, random_state=0)

    # A more complex expression: loc = 0 + sqrt(9) - Log(2) = 0 + 3 - 1 = 2
    loc = Constant(0) + (Constant(9) ** 0.5) - Log(math.e)
    samples3 = Distribution("norm", loc=loc).sample(99, random_state=0)

    np.testing.assert_allclose(samples1, samples2)
    np.testing.assert_allclose(samples1, samples3)


def test_correlations():
    # Test that inducing correlations leads to samples with approximately the
    # same observed correlations as the desired correlations
    a = Distribution("norm", loc=0, scale=1)
    b = Distribution("norm", loc=0, scale=1)
    c = Distribution("norm", loc=0, scale=1)
    d = Distribution("norm", loc=0, scale=1)
    expression = a + b + c + d

    # This is not a valid correlation matrix (not pos.def)
    # - but probabilit will fix that
    corr_mat = np.array([[1.0, 0.8, 0.5], [0.8, 1.0, 0.8], [0.5, 0.8, 1.0]])
    expression.correlate(a, b, c, corr_mat=corr_mat)

    expression.sample(999, random_state=42)

    observed_corr_mat = np.corrcoef(
        np.vstack([a.samples_, b.samples_, c.samples_, d.samples_])
    )
    desired_corr_mat = np.eye(4)
    desired_corr_mat[:3, :3] = corr_mat

    np.testing.assert_allclose(observed_corr_mat, desired_corr_mat, atol=0.075)


def test_total_correlations_larger_than_sample_size():
    # This test verifies that rank-based correlation induction works even when
    # the total number of correlated variables exceeds the sample size, as
    # long as each correlation group is smaller than the sample size.
    a = Distribution("norm", loc=0, scale=1)
    b = Distribution("norm", loc=0, scale=1)
    c = Distribution("norm", loc=0, scale=1)
    d = Distribution("norm", loc=0, scale=1)
    e = Distribution("norm", loc=0, scale=1)
    f = Distribution("norm", loc=0, scale=1)
    expression = a + b + c + d + e + f

    corr_mat_ab = np.array([[1.0, 0.5], [0.5, 1.0]])
    corr_mat_cd = np.array([[1.0, -0.5], [-0.5, 1.0]])
    corr_mat_ef = np.array([[1.0, 0.3], [0.3, 1.0]])

    expression.correlate(a, b, corr_mat=corr_mat_ab)
    expression.correlate(c, d, corr_mat=corr_mat_cd)
    expression.correlate(e, f, corr_mat=corr_mat_ef)

    # Smoketest. Should not raise even though samples < variables
    expression.sample(size=5, random_state=42, method="lhs")


def test_error_when_overlapping_correlations():
    a = Distribution("norm", loc=0, scale=1)
    b = Distribution("norm", loc=0, scale=1)
    c = Distribution("norm", loc=0, scale=1)
    expression = a + b + c

    corr_mat_ab = np.array([[1.0, 0.5], [0.5, 1.0]])
    corr_mat_ac = np.array([[1.0, -0.5], [-0.5, 1.0]])

    expression.correlate(a, b, corr_mat=corr_mat_ab)
    expression.correlate(a, c, corr_mat=corr_mat_ac)

    # Sampling should raise an error due to overlapping
    # correlation groups
    with pytest.raises(ValueError, match=r"Correlations specified more than once"):
        expression.sample(size=5, random_state=42, method="lhs")


def test_correlate_rejects_non_symmetric_matrix():
    a, b = Distribution("norm"), Distribution("norm")
    corr_mat = np.array([[1.0, 0.9], [0.1, 1.0]])
    with pytest.raises(ValueError, match="symmetric"):
        (a + b).correlate(a, b, corr_mat=corr_mat)


def test_correlations_with_derived_nodes():
    # Two distributions can be correlated
    a = Distribution("norm", loc=0, scale=1)
    b = Distribution("norm", loc=0, scale=1)
    expression = a + b
    corr_mat = np.array([[1.0, 0.8], [0.8, 1.0]])
    expression.correlate(a, b, corr_mat=corr_mat)
    expression.sample(999, random_state=42)

    # Two distributions that are not compound can be correlated
    b = Distribution("norm", loc=0, scale=Constant(3) ** 2)
    expression = a + b
    expression.correlate(a, b, corr_mat=corr_mat)
    expression.sample(999, random_state=42)

    # A compound distribution can be correlated with another distribution
    scale = Distribution("expon", 1)
    b = Distribution("norm", loc=0, scale=scale)
    expression = a + b
    expression.correlate(a, b, corr_mat=corr_mat)
    expression.sample(999, random_state=42)

    # If one distribution is a parent of another, they cannot be correlated
    # because the dependency structure potentially already imposes a correlation.

    # The dependency induces correlations:
    a = Distribution("norm", loc=0, scale=1)
    b = Distribution("norm", loc=a, scale=1)
    b.correlate(a, b, corr_mat=corr_mat)
    with pytest.raises(ValueError, match="Cannot correlate"):
        b.sample(999, random_state=42)

    # The following is equivalent, and is also disallowed:
    a = Distribution("norm", loc=0, scale=1)
    b = a + Distribution("norm", loc=0, scale=1)
    b.correlate(a, b, corr_mat=corr_mat)
    with pytest.raises(ValueError, match="Cannot correlate"):
        b.sample(999, random_state=42)

    # Some dependencies do not induce correlations, such as:
    a = Distribution("norm", loc=0, scale=1)
    b = Distribution("norm", loc=0, scale=abs(a))
    # But they are still disallowed:
    b.correlate(a, b, corr_mat=corr_mat)
    with pytest.raises(ValueError, match="Cannot correlate"):
        b.sample(999, random_state=42)

    # In general, two nodes A and B can only be correlated if their
    # ancestors (including themselves) are disjoint sets.


@pytest.mark.parametrize("correlator", ["imanconover", "permutation", "composite"])
@pytest.mark.parametrize("gc_strategy", [None, []])
def test_correlations_preserve_derived_node_relationships(correlator, gc_strategy):
    a = Distribution("norm")
    b = 2 * a
    c = Distribution("norm")
    # Keep c in the graph without changing the identity.
    result = b - 2 * a + (c - c)
    result.correlate(c, b, corr_mat=np.array([[1.0, 0.8], [0.8, 1.0]]))

    samples = result.sample(
        99, random_state=0, correlator=correlator, gc_strategy=gc_strategy
    )

    np.testing.assert_array_equal(samples, np.zeros(99))


@pytest.mark.parametrize(
    ("operation", "expected_values"),
    [
        pytest.param(lambda event: event + event, [0, 2], id="addition"),
        pytest.param(lambda event: -event, [-1, 0], id="negation"),
    ],
)
def test_correlations_preserve_boolean_arithmetic(operation, expected_values):
    event = Distribution("norm") > 0
    other = Distribution("norm")
    result = operation(event) + (other - other)
    result.correlate(event, other, corr_mat=np.array([[1.0, 0.5], [0.5, 1.0]]))

    samples = result.sample(99, random_state=0)

    np.testing.assert_array_equal(np.unique(samples), expected_values)


def test_correlations_preserve_tied_derived_samples():
    a = Distribution("uniform", scale=4)
    b = Floor(a)
    c = Distribution("poisson", mu=3)
    result = b - Floor(a) + (c - c)
    result.correlate(c, b, corr_mat=np.array([[1.0, 0.8], [0.8, 1.0]]))
    q = (np.arange(100) + 0.5) / 100
    quantiles = np.column_stack((q, np.random.default_rng(0).permutation(q)))

    samples = result.sample_from_quantiles(quantiles, random_state=0)

    np.testing.assert_array_equal(samples, np.zeros(100))
    np.testing.assert_array_equal(np.sort(a.samples_), 4 * q)


def test_correlations_preserve_compound_distribution_support():
    a = Distribution("norm")
    b = Distribution("uniform", loc=a, scale=1)
    c = Distribution("norm")
    result = b - a + (c - c)
    result.correlate(c, b, corr_mat=np.array([[1.0, 0.8], [0.8, 1.0]]))

    samples = result.sample(99, random_state=0)

    assert np.all((samples >= 0) & (samples <= 1))


@pytest.mark.parametrize("derived_first", [False, True])
def test_correlations_preserve_discrete_compound_support(derived_first):
    trials = Distribution("poisson", mu=3)
    successes = Distribution("binom", n=trials, p=0.5)
    other = Distribution("poisson", mu=3)
    result = successes - trials + (other - other)
    variables = (successes, other) if derived_first else (other, successes)
    result.correlate(*variables, corr_mat=np.array([[1.0, 0.8], [0.8, 1.0]]))

    samples = result.sample(99, random_state=0)

    assert np.all(samples <= 0)


def test_correlations_preserve_multivariate_relationships():
    a, b = MultivariateDistribution("dirichlet", alpha=[1, 2])
    c = Distribution("norm")
    result = a + b + (c - c)
    result.correlate(c, a, corr_mat=np.array([[1.0, 0.8], [0.8, 1.0]]))

    samples = result.sample(99, random_state=0)

    np.testing.assert_allclose(samples, np.ones(99))


@pytest.mark.parametrize(
    "make_derived",
    [
        pytest.param(lambda a: 2 * a, id="transform"),
        pytest.param(lambda a: Distribution("norm", loc=a), id="compound"),
    ],
)
def test_correlations_require_permutations_for_derived_nodes(make_derived):
    a = Distribution("norm")
    b = make_derived(a)
    c = Distribution("norm")
    result = NoOp(c, b)
    result.correlate(c, b, corr_mat=np.array([[1.0, 0.8], [0.8, 1.0]]))

    with pytest.raises(ValueError, match="not a permutation of its samples"):
        result.sample(99, random_state=0, correlator="cholesky")


def test_cholesky_correlations_with_constant_parameters():
    a = Distribution("norm", scale=Constant(3) ** 2)
    b = Distribution("norm")
    result = NoOp(a, b)
    corr_mat = np.array([[1.0, 0.8], [0.8, 1.0]])
    result.correlate(a, b, corr_mat=corr_mat)

    result.sample(99, random_state=0, correlator="cholesky")

    np.testing.assert_allclose(np.corrcoef(a.samples_, b.samples_), corr_mat)


def test_correlations_with_truncated_lognorm():
    # This is an example where the user wants to correlate
    # truncated lognomal variables with something else.
    # The truncated logormal is not defined in scipy, but we can create it
    # by using Exp(Lognormal())
    desired_corr = 0.5

    # Create two distributions
    a = Distribution("norm", loc=0, scale=1)
    b = Exp(TruncatedNormal(0, 1, low=-1, high=2))

    # Induce correlations
    result = NoOp(a, b)
    corr_mat = np.array([[1.0, desired_corr], [desired_corr, 1.0]])
    result.correlate(a, b, corr_mat=corr_mat)

    # Sample
    result.sample(999, random_state=42, method="lhs")

    observed_corr = sp.stats.pearsonr(a.samples_, b.samples_).statistic
    np.testing.assert_allclose(observed_corr, desired_corr, atol=0.02)


def test_all_correlations_at_unity():
    # 1. Test that a correlation matrices with all entries at 1.0 works
    # 2. Test that the resulting observed matrix is very close

    a = Distribution("norm", loc=0, scale=1)
    b = Distribution("norm", loc=0, scale=1)
    c = Distribution("norm", loc=0, scale=1)
    expression = a + b + c

    corr_mat = np.ones((3, 3))
    expression.correlate(a, b, c, corr_mat=corr_mat)
    expression.sample(999, random_state=42, method="lhs")

    obs_corr = np.corrcoef(np.array([a.samples_, b.samples_, c.samples_]))
    assert np.linalg.norm(obs_corr - corr_mat) <= 0.00015


def test_off_diagonal_correlations():
    """Create two groups of variables, then that each group attains desired
    correlations. Then check that cross-correlations between the two
    groups are close to zero.
    """

    # First group
    a = Distribution("norm", loc=0, scale=1)
    b = Distribution("norm", loc=0, scale=1)
    c = Distribution("norm", loc=0, scale=1)
    corr1 = np.ones(shape=(3, 3)) * 0.5
    np.fill_diagonal(corr1, 1.0)

    # Second group
    d = Distribution("norm", loc=0, scale=1)
    e = Distribution("norm", loc=0, scale=1)
    f = Distribution("norm", loc=0, scale=1)
    corr2 = np.ones(shape=(3, 3)) * 0.8
    np.fill_diagonal(corr2, 1.0)

    # Apply correlations and sample expression
    expression = a + b + c + d + e + f
    expression.correlate(a, b, c, corr_mat=corr1)
    expression.correlate(d, e, f, corr_mat=corr2)
    expression.sample(size=999, random_state=42, method="lhs")

    def rmse(A):
        return np.sqrt(np.mean((A) ** 2))

    # Verify each correlation group individually
    obs_corr1 = np.corrcoef(np.array([a.samples_, b.samples_, c.samples_]))
    obs_corr2 = np.corrcoef(np.array([d.samples_, e.samples_, f.samples_]))

    assert rmse(obs_corr1 - corr1) <= 0.005
    assert rmse(obs_corr2 - corr2) <= 0.005

    # Verify that cross diagonal terms (off diagonals in block) are close to 0
    obs_corr = np.corrcoef(np.array([var.samples_ for var in [a, b, c, d, e, f]]))
    assert rmse(obs_corr - sp.linalg.block_diag(corr1, corr2)) <= 0.05
