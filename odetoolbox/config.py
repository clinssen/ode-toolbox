#
# config.py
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

import copy


class Config:
    r"""Static class to store global configuration options.

    Options are stored in the static dict ``config``. Access using either :python:`Config().key` or :python:`Config()["key"]` or :python:`Config.config["key"]`.

    There are two kinds of options:

    - model options (``MODEL_OPTIONS``) describe the model and how it is simulated during stiffness testing; they are specified in the ``"options"`` dictionary of the input;
    - API options (``API_OPTIONS``) describe what the caller needs, such as the naming conventions of the generated code, or how much effort to spend on simplification; they are passed as keyword arguments to :py:func:`odetoolbox.analysis`. They cannot be specified in the ``"options"`` dictionary of the input.

    The options persist across invocations of ODE-toolbox in the same process; call :py:meth:`reset` to restore the default values.
    """

    MODEL_OPTIONS = ("input_time_symbol",
                     "sim_time",
                     "max_step_size",
                     "integration_accuracy_abs",
                     "integration_accuracy_rel",
                     "random_seed")

    API_OPTIONS = ("simplify_expression",
                   "expression_simplification_threshold",
                   "output_timestep_symbol",
                   "differential_order_symbol",
                   "propagators_prefix",
                   "forbidden_names",
                   "use_alternative_expM",
                   "max_float_to_int_bits",
                   "preserve_expressions",
                   "allow_time_dependent_propagators")

    _default_config = {
        # model options
        "input_time_symbol": "t",
        "sim_time": 100E-3,
        "max_step_size": 999.,
        "integration_accuracy_abs": 1E-6,
        "integration_accuracy_rel": 1E-6,
        "random_seed": 123,
        # API options
        "simplify_expression": "collect_parameters(sympy.simplify(expr))",
        "expression_simplification_threshold": 2500,
        "output_timestep_symbol": "__h",
        "differential_order_symbol": "__d",
        "propagators_prefix": "__P",
        "forbidden_names": ["oo", "zoo", "nan", "NaN", "__h"],
        "use_alternative_expM": False,
        "max_float_to_int_bits": 23,
        "preserve_expressions": False,
        "allow_time_dependent_propagators": False
    }

    config = copy.deepcopy(_default_config)

    @classmethod
    def reset(cls):
        r"""Restore all options to their default values."""
        cls.config = copy.deepcopy(cls._default_config)

    @classmethod
    def coerce(cls, key, value):
        r"""Convert ``value`` to the type of the default value of option ``key``, if ``value`` is a string and the default value is a boolean or a number (options in JSON input are typically formatted as strings)."""
        default = cls._default_config[key]
        if not isinstance(value, str):
            return value

        if isinstance(default, bool):
            if value.strip().lower() in ["true", "1"]:
                return True

            if value.strip().lower() in ["false", "0"]:
                return False

            raise ValueError("Value \"" + value + "\" for option \"" + key + "\" should be a boolean")

        if isinstance(default, int):
            return int(value)

        if isinstance(default, float):
            return float(value)

        return value

    def __getitem__(self, key):
        return Config.config[key]

    def __getattr__(self, key):
        return Config.config[key]

    def keys(self):
        return Config.config.keys()
