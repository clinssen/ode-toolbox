#
# test_config.py
#
# This file is part of the NEST ODE toolbox.
#
# Copyright (C) 2017 The NEST Initiative
#
# The NEST ODE toolbox is free software: you can redistribute it
# and/or modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation, either version 2 of
# the License, or (at your option) any later version.
#
# The NEST ODE toolbox is distributed in the hope that it will be
# useful, but WITHOUT ANY WARRANTY; without even the implied warranty
# of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with NEST.  If not, see <http://www.gnu.org/licenses/>.
#


import pytest

import odetoolbox
import odetoolbox.stiffness
import odetoolbox.system_of_shapes
from odetoolbox.config import Config
from odetoolbox.shapes import MalformedInputException

try:
    import pygsl.odeiv as odeiv
    PYGSL_AVAILABLE = True
except ImportError:
    PYGSL_AVAILABLE = False


def _analytic_indict(options=None):
    indict = {"dynamics": [{"expression": "x' = -x / tau",
                            "initial_value": "1"}],
              "parameters": {"tau": "10."}}
    if options is not None:
        indict["options"] = options

    return indict


def _numeric_indict(options=None):
    indict = {"dynamics": [{"expression": "x' = -x**2 / tau",
                            "initial_value": "1"}],
              "parameters": {"tau": "10."}}
    if options is not None:
        indict["options"] = options

    return indict


class TestConfig:
    r"""Test the handling of model options (in the input) and API options (passed as parameters to analysis())."""

    def teardown_method(self):
        Config.reset()

    def test_api_option_as_parameter(self):
        solver_dict = odetoolbox.analysis(_analytic_indict(), disable_stiffness_check=True, generated_symbols_prefix="__Q")
        assert all(key.startswith("__QP__") for key in solver_dict[0]["propagators"].keys())

    def test_generated_symbols_prefix_cse(self):
        r"""Test that ``generated_symbols_prefix`` is applied to both propagators and CSE temporaries."""
        indict = {"dynamics": [{"expression": "x' = -x / tau", "initial_value": "1"},
                               {"expression": "y' = -y / tau", "initial_value": "1"}],
                  "parameters": {"tau": "10."}}
        solver_dict = odetoolbox.analysis(indict, disable_stiffness_check=True, generated_symbols_prefix="__Q")
        assert all(key.startswith("__QP__") for key in solver_dict[0]["propagators"].keys())
        assert solver_dict[0]["cse"]["propagators"]
        assert all(key.startswith("__Qcse_") for key in solver_dict[0]["cse"]["propagators"].keys())

    @pytest.mark.parametrize("key", Config.API_OPTIONS)
    def test_api_option_in_input(self, key):
        r"""Test that API options cannot be specified in the input."""
        with pytest.raises(MalformedInputException, match=key):
            odetoolbox.analysis(_analytic_indict(options={key: Config._default_config[key]}), disable_stiffness_check=True)

    def test_unknown_option(self):
        with pytest.raises(MalformedInputException):
            odetoolbox.analysis(_analytic_indict(options={"no_such_option": "1"}), disable_stiffness_check=True)

    def test_use_alternative_expM(self, monkeypatch):
        r"""Test that the ``use_alternative_expM`` parameter is not ignored."""
        calls = []
        orig_expMt = odetoolbox.system_of_shapes.expMt

        def spy_expMt(*args, **kwargs):
            calls.append(args)
            return orig_expMt(*args, **kwargs)

        monkeypatch.setattr(odetoolbox.system_of_shapes, "expMt", spy_expMt)

        odetoolbox.analysis(_analytic_indict(), disable_stiffness_check=True, use_alternative_expM=True)

        assert calls

    @pytest.mark.skipif(not PYGSL_AVAILABLE, reason="Cannot run stiffness test if GSL is not installed.")
    @pytest.mark.parametrize("random_seed", [42, "42"])
    def test_random_seed(self, monkeypatch, random_seed):
        r"""Test that ``random_seed`` is accepted in the input and passed on to the stiffness tester."""
        kwargs_log = []

        class MockStiffnessTester:
            def __init__(self, *args, **kwargs):
                kwargs_log.append(kwargs)

            def check_stiffness(self):
                return None

        monkeypatch.setattr(odetoolbox, "StiffnessTester", MockStiffnessTester)

        odetoolbox.analysis(_numeric_indict(options={"random_seed": random_seed}))
        assert kwargs_log[0]["random_seed"] == 42

        with pytest.raises(MalformedInputException):
            odetoolbox.analysis(_numeric_indict(options={"random_seed": -1}))

    @pytest.mark.skipif(not PYGSL_AVAILABLE, reason="Cannot run stiffness test if GSL is not installed.")
    @pytest.mark.parametrize("options", [None, {}, {"sim_time": "0.5"}])
    def test_stiffness_tester_options(self, monkeypatch, options):
        r"""Test that the stiffness tester uses the values of the global options, also when the input does not contain an ``options`` dictionary."""
        testers = []

        class MockStiffnessTester(odetoolbox.stiffness.StiffnessTester):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                testers.append(self)

            def check_stiffness(self):
                return None

        monkeypatch.setattr(odetoolbox, "StiffnessTester", MockStiffnessTester)

        odetoolbox.analysis(_numeric_indict(options=options))
        expected_sim_time = 0.5 if options else Config._default_config["sim_time"]
        assert testers[0].sim_time == expected_sim_time
        assert testers[0].max_step_size == Config._default_config["max_step_size"]
        assert testers[0].integration_accuracy_abs == Config._default_config["integration_accuracy_abs"]
        assert testers[0].integration_accuracy_rel == Config._default_config["integration_accuracy_rel"]
        assert testers[0].random_seed == Config._default_config["random_seed"]

    def test_preserve_expressions(self):
        indict = _numeric_indict()
        solver_dict = odetoolbox.analysis(indict, disable_stiffness_check=True, preserve_expressions=["x"])
        assert solver_dict[0]["update_expressions"]["x"] == "-x**2 / tau"

        solver_dict = odetoolbox.analysis(indict, disable_stiffness_check=True)
        assert solver_dict[0]["update_expressions"]["x"] != "-x**2 / tau"
