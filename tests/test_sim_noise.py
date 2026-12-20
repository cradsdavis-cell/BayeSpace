import numpy as np
from regression_toolbox.model import Model
from visualisation_toolbox.domain import Domain
from data_processing.sim_data_processor import SimDataProcessor


def simulate(name, **noise):
    # y = x + 5 on [0, 1]: model values between 5 and 6
    model = Model('line').add_fixed_model_param('a', 1.0).add_fixed_model_param('b', 5.0)
    dom = Domain(1, 'linear').add_domain_param('min', 0).add_domain_param('max', 1).add_domain_param('n_points', 4000)
    dom.build_domain()
    sdp = SimDataProcessor(name, model, dom, noise_dist='gaussian', plot_data=False, train_test_split=1.0, **noise)
    data, _ = sdp.process_data()
    return data['y'].to_numpy(), data['y_true'].to_numpy()


def test_noise_level_is_the_standard_deviation(workdir):
    np.random.seed(1)
    y, mu = simulate('noise_level', noise_level=0.5)
    resid = y - mu
    assert abs(resid.std() - 0.5) < 0.03      # up to v0.2.0 this came out as 0.5**2 = 0.25
    assert abs(resid.mean()) < 0.03


def test_noise_percentage_is_a_fraction_of_the_model_value(workdir):
    np.random.seed(2)
    y, mu = simulate('noise_percentage', noise_percentage=0.1)
    rel = (y - mu) / mu
    assert abs(rel.std() - 0.1) < 0.006       # 10 percent; up to v0.2.0 the sd was (0.1*mu)**2, i.e. 5 to 6 percent here
