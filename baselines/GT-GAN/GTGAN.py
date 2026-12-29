"""
GT-GAN (Jeon et al., NeurIPS 2022) on the benchmark datasets (etth1, etth2, stocks, eeg, exchange_rate, mujoco, energy),
for any window length T.

  python GTGAN.py --data etth1 --seq-len 64 --seed 1 --name gtgan_etth1_T64_s1

trains GT-GAN, generates --num-samples windows and writes outputs/<name>/{real_samples.npy, generated_samples.npy,
config.yaml} for evaluation/evaluate.py and evaluation/memorization.py.

The networks are the official ones (classes below copied unchanged from the official GTGAN_energy.py, except that the
GRU-ODE networks create their hidden state on the device of their input instead of on 'cuda'). The training loop is the
official one for regular data, with the window length as a parameter. Changes from the official scripts:
- the window length T replaces the hard-coded 24 (time grid 0..T-1, final index T-1);
- the spline coefficients of each batch are computed when the batch is drawn instead of once for the whole dataset and
  cached on disk (identical values; the cache did not depend on T and would not fit in GPU memory at T = 1024);
- the generator runs through run_latent_ctfp_model5_2 for every dataset: the Stocks script's _5_3 variant sizes the
  latent with the window length and only works when T equals the hidden size (24);
- the moment-matching loss is computed per time step and channel, as in the Stocks script for regular data (the Energy
  script flattens the batch to skip missing values, which regular data do not have);
- the data are the benchmark files in data/, min-max scaled per channel as in GT-GAN, in their original time order
  (GT-GAN's loaders reverse the series, TimeGAN's convention; no other model in the benchmark does);
- no pre-trained weights are loaded, the TensorFlow metrics and t-SNE plots run during training are removed, and the
  random seed is a parameter (the official scripts fix it to 7777);
- the observation times passed to the GRU-ODE networks stay on the CPU. Those networks only use them to count Euler steps
  between observations, so the result is unchanged, without a GPU synchronisation at every step.
Samples are generated in eval mode, as in the official test scripts (CNF tolerances --test_atol/--test_rtol).
"""
import os
import pathlib
from itertools import chain

import numpy as np
import pandas as pd
import torch
from scipy.io import arff
from torch import nn, optim
from torch.nn import functional as F
from torchdiffeq import odeint

import controldiffeq
from ctfp_tools import parse_arguments, run_latent_ctfp_model5_2 as run_model
from gru_ode_bayes.models import FullGRUODECell_Autonomous
from train_misc import build_model_tabular_nonlinear, create_regularization_fns, set_cnf_options

HERE = pathlib.Path(__file__).resolve().parent
FILES = {"etth1": "ETT-small/ETTh1.csv", "etth2": "ETT-small/ETTh2.csv", "stocks": "stocks/stock_data.csv",
         "energy": "energy/energy_data.csv", "exchange_rate": "exchange_rate/exchange_rate.txt",
         "eeg": "EEG/EEG_Eye_State.arff"}

# The authors' settings: README commands for Stocks and Energy, Table 18 of the paper for MuJoCo (its number of joint
# steps is not given, Energy's is used). The datasets GT-GAN was not run on use the Energy settings.
PRESETS = {
    "stocks": dict(atol=1e-2, rtol=1e-3, max_steps=8500, first_epoch=10000, last_activation_r="softplus",
                   kinetic_energy=0.01, jacobian_norm2=0.05, directional_penalty=0.01),
    "energy": dict(atol=1e-3, rtol=1e-3, max_steps=6000, first_epoch=5000, last_activation_r="sigmoid",
                   kinetic_energy=0.5, jacobian_norm2=0.1, directional_penalty=0.01),
    "mujoco": dict(atol=1e-3, rtol=1e-2, max_steps=6000, first_epoch=5000, last_activation_r="sigmoid",
                   kinetic_energy=0.05, jacobian_norm2=0.01, directional_penalty=0.01),
}
for _d in ("etth1", "etth2", "exchange_rate", "eeg"):
    PRESETS[_d] = PRESETS["energy"]


def normalize(data):  # official (time_dataset.py): min-max per channel
    numerator = data - np.min(data, 0)
    denominator = np.max(data, 0) - np.min(data, 0)
    return numerator / (denominator + 1e-7)


def load_windows(name, T):
    """All length-T windows of a dataset (stride 1, in time order), shape (n, T, channels), scaled to [0, 1]."""
    if name == "mujoco":  # independent rollouts, scaled jointly as in GT-GAN's MujocoDataset
        x = np.load(HERE / "data" / "mujoco" / f"mujoco_{T}.npy").astype(np.float64)
        return normalize(x.reshape(-1, x.shape[2])).reshape(x.shape).astype(np.float32)
    path = HERE / "data" / FILES[name]
    if name == "eeg":
        s = pd.DataFrame(arff.loadarff(path)[0]).values[:, :-1]          # drop the eye-state label
    elif name == "exchange_rate":
        s = pd.read_csv(path, header=None).values
    elif name in ("etth1", "etth2"):
        s = pd.read_csv(path).values[:, 1:]                               # drop the date
    else:
        s = pd.read_csv(path).values
    s = normalize(s.astype(np.float64))
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(s, T, axis=0).transpose(0, 2, 1), dtype=np.float32)


class Net(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        num_layers,
        rnn=nn.GRU,
        activation_fn=torch.sigmoid,
    ):
        super().__init__()
        self.rnn = rnn(input_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, output_size)
        self.activation_fn = activation_fn

    def forward(self, x):
        x, _ = self.rnn(x)
        x = self.linear(x)
        if self.activation_fn is not None:
            x = self.activation_fn(x)
        return x


class Net2(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        num_layers,
        rnn=nn.GRU,
        activation_fn=torch.sigmoid,
    ):
        super().__init__()
        self.rnn = rnn(input_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, output_size)
        self.activation_fn = activation_fn

    def forward(self, x):
        _, x = self.rnn(x)
        x = self.linear(x)
        if self.activation_fn is not None:
            x = self.activation_fn(x)
        return x


class ContinuousRNNConverter(torch.nn.Module):
    def __init__(self, input_channels, hidden_channels, model):
        super(ContinuousRNNConverter, self).__init__()

        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.model = model

        out_base = torch.zeros(self.input_channels +
                               self.hidden_channels, self.input_channels)
        for i in range(self.input_channels):
            out_base[i, i] = 1
        self.register_buffer('out_base', out_base)

    def extra_repr(self):
        return "input_channels: {}, hidden_channels: {}".format(self.input_channels, self.hidden_channels)

    def forward(self, z):
        # z is a tensor of shape (..., input_channels + hidden_channels)
        x = z[..., :self.input_channels]
        h = z[..., self.input_channels:]
        # In theory the hidden state must lie in this region. And most of the time it does anyway! Very occasionally
        # it escapes this and breaks everything, though. (Even when using adaptive solvers or small step sizes.) Which
        # is kind of surprising given how similar the GRU-ODE is to a standard negative exponential problem, we'd
        # expect to get absolute stability without too much difficulty. Maybe there's a bug in the implementation
        # somewhere, but not that I've been able to find... (and h does only escape this region quite rarely.)
        h = h.clamp(-1, 1)
        # model_out is a tensor of shape (..., hidden_channels)
        model_out = self.model(x, h)
        batch_dims = model_out.shape[:-1]
        out = self.out_base.repeat(*batch_dims, 1, 1).clone()
        out[..., self.input_channels:, 0] = model_out
        return out


class FinalTanh(torch.nn.Module):
    def __init__(self, input_channels, hidden_channels, hidden_hidden_channels, num_hidden_layers):
        super(FinalTanh, self).__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.hidden_hidden_channels = hidden_hidden_channels
        self.num_hidden_layers = num_hidden_layers

        self.linear_in = torch.nn.Linear(
            hidden_channels, hidden_hidden_channels)
        self.linears = torch.nn.ModuleList(torch.nn.Linear(hidden_hidden_channels, hidden_hidden_channels)
                                           for _ in range(num_hidden_layers - 1))
        self.linear_out = torch.nn.Linear(
            hidden_hidden_channels, input_channels * hidden_channels)

    def extra_repr(self):
        return "input_channels: {}, hidden_channels: {}, hidden_hidden_channels: {}, num_hidden_layers: {}" \
               "".format(self.input_channels, self.hidden_channels,
                         self.hidden_hidden_channels, self.num_hidden_layers)

    def forward(self, z):

        z = self.linear_in(z)
        z = z.relu()
        for linear in self.linears:
            z = linear(z)
            z = z.relu()
        z = self.linear_out(z).view(
            *z.shape[:-1], self.hidden_channels, self.input_channels)
        z = z.tanh()
        return z


class NeuralCDE(torch.nn.Module):
    r"""A Neural CDE model. Provides a wrapper around the lower-level cdeint function, to get a flexible Neural CDE
    model.

    Specifically, considering the CDE
    ```
    z_t = z_{t_0} + \int_{t_0}^t f(z_s)dX_s
    ```
    where X is determined by the data, and given some terminal time t_N, then this model first computes z_{t_N}, then
    performs a linear function on it, and then outputs the result.

    It's known that linear functions on CDEs are universal approximators, so this is a very general type of model.
    """

    def __init__(self, func, input_channels, hidden_channels, output_channels, initial=True):
        """
        Arguments:
            func: As cdeint.
            input_channels: How many channels there are in the input.
            hidden_channels: The number of hidden channels, i.e. the size of z_t.
            output_channels: How many channels to perform a linear map to at the end.
            initial: Whether to automatically construct the initial value from data (in which case z0 must not be passed
                during forward()), or to use the one supplied during forward (in which case z0 must be passed during
                forward()).
        """
        if isinstance(func, ContinuousRNNConverter):  # ugly hack
            hidden_channels = hidden_channels + input_channels

        super(NeuralCDE, self).__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.output_channels = output_channels
        self.func = func
        self.initial = initial
        if initial and not isinstance(func, ContinuousRNNConverter):  # very ugly hack
            self.initial_network = torch.nn.Linear(
                input_channels, hidden_channels)
        self.linear = torch.nn.Linear(hidden_channels, output_channels)

        self.activation_fn = torch.sigmoid

    def extra_repr(self):
        return "input_channels={}, hidden_channels={}, output_channels={}, initial={}" \
               "".format(self.input_channels, self.hidden_channels,
                         self.output_channels, self.initial)

    def forward(self, times, coeffs, final_index, z0=None, stream=True, **kwargs):
        """
        Arguments:
            times: The times of the observations for the input path X, e.g. as passed as an argument to
                `controldiffeq.natural_cubic_spline_coeffs`.
            coeffs: The coefficients describing the input path X, e.g. as returned by
                `controldiffeq.natural_cubic_spline_coeffs`.
            final_index: Each batch element may have a different final time. This defines the index within the tensor
                `times` of where the final time for each batch element is.
            z0: See the 'initial' argument to __init__.
            stream: Whether to return the result of the Neural CDE model at all times (True), or just the final time
                (False). Defaults to just the final time. The `final_index` argument is ignored if stream is True.
            **kwargs: Will be passed to cdeint.

        Returns:
            If stream is False, then this will return the terminal time z_T. If stream is True, then this will return
            all intermediate times z_t, for those t f``or which there was data.
        """
        # Extract the sizes of the batch dimensions from the coefficients
        coeff, _, _, _ = coeffs
        batch_dims = coeff.shape[:-2]
        if not stream:
            assert batch_dims == final_index.shape, "coeff.shape[:-2] must be the same as final_index.shape. " \
                                                    "coeff.shape[:-2]={}, final_index.shape={}" \
                                                    "".format(
                                                        batch_dims, final_index.shape)

        cubic_spline = controldiffeq.NaturalCubicSpline(times, coeffs)

        if z0 is None:
            assert self.initial, "Was not expecting to be given no value of z0."
            if isinstance(self.func, ContinuousRNNConverter):  # still an ugly hack
                z0 = torch.zeros(*batch_dims, self.hidden_channels,
                                 dtype=coeff.dtype, device=coeff.device)
            else:
                z0 = self.initial_network(cubic_spline.evaluate(times[0]))
        else:
            assert not self.initial, "Was expecting to be given a value of z0."
            # continuing adventures in ugly hacks
            if isinstance(self.func, ContinuousRNNConverter):
                z0_extra = torch.zeros(
                    *batch_dims, self.input_channels, dtype=z0.dtype, device=z0.device)
                z0 = torch.cat([z0_extra, z0], dim=-1)
        # Figure out what times we need to solve for

        if stream:
            t = times
        else:
            # faff around to make sure that we're outputting at all the times we need for final_index.
            sorted_final_index, inverse_final_index = final_index.unique(
                sorted=True, return_inverse=True)
            if 0 in sorted_final_index:
                sorted_final_index = sorted_final_index[1:]
                final_index = inverse_final_index
            else:
                final_index = inverse_final_index + 1
            if len(times) - 1 in sorted_final_index:
                sorted_final_index = sorted_final_index[:-1]
            t = torch.cat(
                [times[0].unsqueeze(0), times[sorted_final_index], times[-1].unsqueeze(0)])

        # Switch default solver
        if 'method' not in kwargs:
            kwargs['method'] = 'rk4'
        if kwargs['method'] == 'rk4':
            if 'options' not in kwargs:
                kwargs['options'] = {}
            options = kwargs['options']
            if 'step_size' not in options and 'grid_constructor' not in options:
                time_diffs = times[1:] - times[:-1]
                options['step_size'] = time_diffs.min().item()
        # Actually solve the CDE
        z_t = controldiffeq.cdeint(dX_dt=cubic_spline.derivative,
                                   z0=z0,
                                   func=self.func,
                                   t=t,
                                   **kwargs)

        # Organise the output

        if stream:
            # z_t is a tensor of shape (times, ..., channels), so change this to (..., times, channels)
            for i in range(len(z_t.shape) - 2, 0, -1):
                z_t = z_t.transpose(0, i)
        else:
            # final_index is a tensor of shape (...)
            # z_t is a tensor of shape (times, ..., channels)
            final_index_indices = final_index.unsqueeze(
                -1).expand(z_t.shape[1:]).unsqueeze(0)
            z_t = z_t.gather(dim=0, index=final_index_indices).squeeze(0)

        #final_index_indices = final_index.unsqueeze(-1).expand(z_t.shape[1:]).unsqueeze(0).type(torch.int64)
        #z_t = z_t.gather(dim=0, index=final_index_indices).squeeze(0)
        # Linear map and return
        pred_y = self.linear(z_t)
        pred_y = self.activation_fn(pred_y)
        return pred_y


class RecoveryODENetwork(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size, gru_input_size, x_hidden, delta_t, last_activation='identity', solver='euler'):
        ''' 24 24 6 24 48
        Arguments:
            input_size: input shape
            hidden_size: shape of hidden state of GRUODE and GRU
            output_size: output shape
            gru_input_size: input size of GRU (raw input will pass through x_model which change shape input_size to gru_input_size)
            x_hidden: shape going through x_model
            delta_t: integration time step for fixed integrator
            solver: ['euler','midpoint','dopri5']
        '''
        super(RecoveryODENetwork, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.x_hidden = x_hidden
        self.gru_input_size = gru_input_size
        self.delta_t = delta_t
        self.drop_out = 0
        self.solver = solver
        self.impute = False
        self.bias = True

        self.x_model = torch.nn.Sequential(
            torch.nn.Linear(self.input_size, self.x_hidden, bias=self.bias),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=self.drop_out),
            torch.nn.Linear(self.x_hidden, self.gru_input_size, bias=self.bias)
        )
        self.gru_layer = FullGRUODECell_Autonomous(
            self.hidden_size, bias=self.bias)
        self.gru_obs = torch.nn.GRU(
            input_size=self.gru_input_size, hidden_size=self.hidden_size)

        if last_activation == 'identity':
            self.last_layer = None
        elif last_activation == 'softplus':
            self.last_layer = torch.nn.Softplus()
        elif last_activation == 'tanh':
            self.last_layer = torch.nn.Tanh()
        elif last_activation == 'sigmoid':
            self.last_layer = torch.nn.Sigmoid()
        self.rec_linear = torch.nn.Linear(
            self.gru_input_size, self.output_size)

    def ode_step(self, h, func, delta_t, current_time):
        if self.solver == "euler":
            h = h + delta_t * func(t=0, h=h)
        elif self.solver == "midpoint":
            k = h + delta_t / 2 * self.gru_c(h=h)
            h = h + delta_t * func(h=k)
        elif self.solver == "dopri5":
            # Dopri5 solver is only compatible with autonomous ODE.
            assert self.impute == False
            solution, eval_times, eval_vals = odeint(
                func, h, torch.tensor([0, delta_t]))
            h = solution[1, :, :]
        current_time += delta_t
        return h, current_time

    def forward(self, H, times):
        HH = self.x_model(H)
        out = torch.zeros_like(HH)
        h = torch.zeros(HH.shape[0], self.hidden_size).to(HH.device)
        current_time = times[0, 0] - 1
        final_time = times[0, -1]
        for idx, obs_time in enumerate(times[0]):
            while current_time < (obs_time-0.001*self.delta_t):
                if self.solver == 'dopri5':
                    h, current_time = self.ode_step(
                        h, self.gru_layer, obs_time-current_time, current_time)
                else:
                    h, current_time = self.ode_step(
                        h, self.gru_layer, self.delta_t, current_time)
            current_out, tmp = self.gru_obs(torch.reshape(
                HH[:, idx, :], (1, HH.shape[0], HH.shape[-1])), h[None, :, :])
            h = torch.reshape(tmp, (h.shape[0], h.shape[1]))
            out[:, idx, :] = out[:, idx, :] + \
                current_out.reshape(HH.shape[0], HH.shape[-1])
        X_tilde = self.rec_linear(out)
        if self.last_layer != None:
            X_tilde = self.last_layer(X_tilde)
        return X_tilde


class First_ODENetwork(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size, gru_input_size, x_hidden, delta_t, solver='euler'):
        super(First_ODENetwork, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.x_hidden = x_hidden
        self.gru_input_size = gru_input_size
        self.delta_t = delta_t
        self.drop_out = 0
        self.solver = solver
        self.impute = False
        self.bias = True

        self.x_model = torch.nn.Sequential(
            torch.nn.Linear(self.input_size, self.x_hidden, bias=self.bias),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=self.drop_out),
            torch.nn.Linear(self.x_hidden, self.gru_input_size, bias=self.bias)
        )
        self.gru_layer = FullGRUODECell_Autonomous(
            self.hidden_size, bias=self.bias)
        self.gru_obs = torch.nn.GRU(
            input_size=self.gru_input_size, hidden_size=self.hidden_size)
        # self.rec_linear = torch.nn.Linear(self.gru_input_size, self.output_size)

    def ode_step(self, h, func, delta_t, current_time):
        if self.solver == "euler":
            h = h + delta_t * func(t=0, h=h)
        elif self.solver == "midpoint":
            k = h + delta_t / 2 * self.gru_c(h=h)
            h = h + delta_t * func(h=k)
        elif self.solver == "dopri5":
            # Dopri5 solver is only compatible with autonomous ODE.
            assert self.impute == False
            solution, eval_times, eval_vals = odeint(
                func, h, torch.tensor([0, delta_t]))
            h = solution[1, :, :]
        current_time += delta_t
        return h, current_time

    def forward(self, H, times):
        HH = self.x_model(H)
        out = torch.zeros_like(HH)
        h = torch.zeros(HH.shape[0], self.hidden_size).to(HH.device)
        current_time = times[0, 0] - 1
        final_time = times[0, -1]
        for idx, obs_time in enumerate(times[0]):
            while current_time < (obs_time-0.001*self.delta_t):
                if self.solver == 'dopri5':
                    h, current_time = self.ode_step(
                        h, self.gru_layer, obs_time-current_time, current_time)
                else:
                    h, current_time = self.ode_step(
                        h, self.gru_layer, self.delta_t, current_time)
            current_out, tmp = self.gru_obs(torch.reshape(
                HH[:, idx, :], (1, HH.shape[0], HH.shape[-1])), h[None, :, :])
            h = torch.reshape(tmp, (h.shape[0], h.shape[1]))
            out[:, idx, :] = out[:, idx, :] + \
                current_out.reshape(HH.shape[0], HH.shape[-1])
        # X_tilde = self.rec_linear(out)
        # return X_tilde
        return out


class Mid_ODENetwork(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size, gru_input_size, x_hidden, delta_t, solver='euler'):
        super(Mid_ODENetwork, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.x_hidden = x_hidden
        self.gru_input_size = gru_input_size
        self.delta_t = delta_t
        self.drop_out = 0
        self.solver = solver
        self.impute = False
        self.bias = True

        # self.x_model = torch.nn.Sequential(
        #     torch.nn.Linear(self.input_size, self.x_hidden, bias = self.bias),
        #     torch.nn.ReLU(),
        #     torch.nn.Dropout(p = self.drop_out),
        #     torch.nn.Linear(self.x_hidden, self.gru_input_size, bias = self.bias)
        # )
        self.gru_layer = FullGRUODECell_Autonomous(
            self.hidden_size, bias=self.bias)
        self.gru_obs = torch.nn.GRU(
            input_size=self.gru_input_size, hidden_size=self.hidden_size)
        # self.rec_linear = torch.nn.Linear(self.gru_input_size, self.output_size)

    def ode_step(self, h, func, delta_t, current_time):
        if self.solver == "euler":
            h = h + delta_t * func(t=0, h=h)
        elif self.solver == "midpoint":
            k = h + delta_t / 2 * self.gru_c(h=h)
            h = h + delta_t * func(h=k)
        elif self.solver == "dopri5":
            # Dopri5 solver is only compatible with autonomous ODE.
            assert self.impute == False
            solution, eval_times, eval_vals = odeint(
                func, h, torch.tensor([0, delta_t]))
            h = solution[1, :, :]
        current_time += delta_t
        return h, current_time

    def forward(self, H, times):
        # HH = self.x_model(H)
        HH = H
        out = torch.zeros_like(HH)
        h = torch.zeros(HH.shape[0], self.hidden_size).to(HH.device)
        current_time = times[0, 0] - 1
        final_time = times[0, -1]
        for idx, obs_time in enumerate(times[0]):
            while current_time < (obs_time-0.001*self.delta_t):
                if self.solver == 'dopri5':
                    h, current_time = self.ode_step(
                        h, self.gru_layer, obs_time-current_time, current_time)
                else:
                    h, current_time = self.ode_step(
                        h, self.gru_layer, self.delta_t, current_time)
            current_out, tmp = self.gru_obs(torch.reshape(
                HH[:, idx, :], (1, HH.shape[0], HH.shape[-1])), h[None, :, :])
            h = torch.reshape(tmp, (h.shape[0], h.shape[1]))
            out[:, idx, :] = out[:, idx, :] + \
                current_out.reshape(HH.shape[0], HH.shape[-1])
        # X_tilde = self.rec_linear(out)
        # return X_tilde
        return out


class Last_ODENetwork(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size, gru_input_size, x_hidden, delta_t, last_activation='identity', solver='euler'):
        super(Last_ODENetwork, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.x_hidden = x_hidden
        self.gru_input_size = gru_input_size
        self.delta_t = delta_t
        self.drop_out = 0
        self.solver = solver
        self.impute = False
        self.bias = True

        # self.x_model = torch.nn.Sequential(
        #     torch.nn.Linear(self.input_size, self.x_hidden, bias = self.bias),
        #     torch.nn.ReLU(),
        #     torch.nn.Dropout(p = self.drop_out),
        #     torch.nn.Linear(self.x_hidden, self.gru_input_size, bias = self.bias)
        # )
        self.gru_layer = FullGRUODECell_Autonomous(
            self.hidden_size, bias=self.bias)
        self.gru_obs = torch.nn.GRU(
            input_size=self.gru_input_size, hidden_size=self.hidden_size)
        if last_activation == 'identity':
            self.last_layer = None
        elif last_activation == 'softplus':
            self.last_layer = torch.nn.Softplus()
        elif last_activation == 'tanh':
            self.last_layer = torch.nn.Tanh()
        elif last_activation == 'sigmoid':
            self.last_layer = torch.nn.Sigmoid()
        self.rec_linear = torch.nn.Linear(
            self.gru_input_size, self.output_size)

    def ode_step(self, h, func, delta_t, current_time):
        if self.solver == "euler":
            h = h + delta_t * func(t=0, h=h)
        elif self.solver == "midpoint":
            k = h + delta_t / 2 * self.gru_c(h=h)
            h = h + delta_t * func(h=k)
        elif self.solver == "dopri5":
            # Dopri5 solver is only compatible with autonomous ODE.
            assert self.impute == False
            solution, eval_times, eval_vals = odeint(
                func, h, torch.tensor([0, delta_t]))
            h = solution[1, :, :]
        current_time += delta_t
        return h, current_time

    def forward(self, H, times):
        # HH = self.x_model(H)
        HH = H
        out = torch.zeros_like(HH)
        h = torch.zeros(HH.shape[0], self.hidden_size).to(HH.device)
        current_time = times[0, 0] - 1
        final_time = times[0, -1]
        for idx, obs_time in enumerate(times[0]):
            while current_time < (obs_time-0.001*self.delta_t):
                if self.solver == 'dopri5':
                    h, current_time = self.ode_step(
                        h, self.gru_layer, obs_time-current_time, current_time)
                else:
                    h, current_time = self.ode_step(
                        h, self.gru_layer, self.delta_t, current_time)
            current_out, tmp = self.gru_obs(torch.reshape(
                HH[:, idx, :], (1, HH.shape[0], HH.shape[-1])), h[None, :, :])
            h = torch.reshape(tmp, (h.shape[0], h.shape[1]))
            out[:, idx, :] = out[:, idx, :] + \
                current_out.reshape(HH.shape[0], HH.shape[-1])
        X_tilde = self.rec_linear(out)
        if self.last_layer != None:
            X_tilde = self.last_layer(X_tilde)
        return X_tilde


class Multi_Layer_ODENetwork(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size, gru_input_size, x_hidden, delta_t, num_layer, last_activation='identity', solver='euler'):
        super(Multi_Layer_ODENetwork, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.x_hidden = x_hidden
        self.gru_input_size = gru_input_size
        self.delta_t = delta_t
        self.drop_out = 0
        self.solver = solver
        self.impute = False
        self.bias = True
        self.num_layer = num_layer
        self.last_activation= last_activation

        if num_layer == 1:
            self.model = RecoveryODENetwork(input_size=input_size, hidden_size=hidden_size, output_size=output_size,
                                            gru_input_size=gru_input_size, x_hidden=x_hidden, last_activation=self.last_activation,delta_t=delta_t, solver=solver)
        elif num_layer == 2:
            self.model = torch.nn.ModuleList(
                [
                    First_ODENetwork(input_size=input_size, hidden_size=hidden_size, output_size=hidden_size,
                                     gru_input_size=gru_input_size, x_hidden=x_hidden, delta_t=delta_t, solver=solver),
                    Last_ODENetwork(input_size=hidden_size, hidden_size=hidden_size, output_size=output_size,
                                    gru_input_size=gru_input_size, x_hidden=x_hidden, last_activation=self.last_activation,delta_t=delta_t, solver=solver)
                ]
            )
        else:
            self.model = torch.nn.ModuleList()
            for i in range(num_layer):
                if i == 0:
                    self.model.append(First_ODENetwork(input_size=input_size, hidden_size=hidden_size, output_size=hidden_size,
                                      gru_input_size=gru_input_size, x_hidden=x_hidden, delta_t=delta_t, solver=solver))
                elif i == num_layer-1:
                    self.model.append(Last_ODENetwork(input_size=hidden_size, hidden_size=hidden_size, output_size=output_size,
                                      gru_input_size=gru_input_size, x_hidden=x_hidden,last_activation=self.last_activation, delta_t=delta_t, solver=solver))
                else:
                    self.model.append(Mid_ODENetwork(input_size=hidden_size, hidden_size=hidden_size, output_size=hidden_size,
                                      gru_input_size=gru_input_size, x_hidden=x_hidden, delta_t=delta_t, solver=solver))

    def forward(self, H, times):
        if self.num_layer == 1:
            out = self.model(H, times)
        else:
            out = H
            for model in self.model:
                out = model(out, times)
        return out




def train(args, windows, device, embedder, generator, supervisor, recovery, discriminator, gamma):
    T, batch_size = args.seq_len, args.batch_size
    time = torch.arange(T, dtype=torch.float32, device=device)
    final_index = torch.full((batch_size,), T - 1.0, device=device)
    obs = torch.arange(T, dtype=torch.float32).repeat(batch_size, 1)  # observation times (CPU), see the module docstring
    times = time[None, :, None].repeat(batch_size, 1, 1)

    def draw_batch():  # official: random windows without replacement, with their natural cubic spline coefficients
        x = torch.from_numpy(windows[torch.randperm(len(windows))[:batch_size].numpy()]).to(device)
        return x, controldiffeq.natural_cubic_spline_coeffs(time, x)

    def _loss_e_t0(x_tilde, x):
        return F.mse_loss(x_tilde, x)

    def _loss_e_0(loss_e_t0):
        return torch.sqrt(loss_e_t0) * 10

    def _loss_g_u(y_fake):
        return F.binary_cross_entropy_with_logits(y_fake, torch.ones_like(y_fake))

    def _loss_g_v(x_hat, x):
        loss_g_v1 = torch.mean(
            torch.abs(torch.sqrt(torch.var(x_hat, 0) + 1e-6) -
                      torch.sqrt(torch.var(x, 0) + 1e-6))
        )
        loss_g_v2 = torch.mean(
            torch.abs(torch.mean(x_hat, 0) - torch.mean(x, 0)))
        return loss_g_v1 + loss_g_v2

    def _loss_g3(loss_g_u, loss_g_v):
        return loss_g_u + 100 * loss_g_v

    def _loss_d2(y_real, y_fake):
        loss_d_real = F.binary_cross_entropy_with_logits(
            y_real, torch.ones_like(y_real))
        loss_d_fake = F.binary_cross_entropy_with_logits(
            y_fake, torch.zeros_like(y_fake))
        return loss_d_real + loss_d_fake

    optimizer_er = optim.Adam(chain(embedder.parameters(), recovery.parameters()))
    optimizer_gs = optim.Adam(generator.parameters())
    optimizer_d = optim.Adam(discriminator.parameters())

    embedder.train()
    generator.train()
    supervisor.train()
    recovery.train()
    discriminator.train()

    print("Start Embedding Network Training")
    for step in range(1, args.first_epoch + 1):
        x, train_coeffs = draw_batch()
        h = embedder(time, train_coeffs, final_index)
        x_tilde = recovery(h, obs)
        loss_e_t0 = _loss_e_t0(x_tilde, x)
        loss_e_0 = _loss_e_0(loss_e_t0)
        optimizer_er.zero_grad()
        loss_e_0.backward()
        optimizer_er.step()
        if step % 100 == 0:
            print(f"step: {step}/{args.first_epoch}, loss_e: {np.sqrt(loss_e_t0.item()):.4f}", flush=True)
    print("Finish Embedding Network Training")

    print("Start Joint Training")
    for step in range(1, args.max_steps + 1):
        for _ in range(2):
            generator.train()
            supervisor.train()
            recovery.train()

            x, train_coeffs = draw_batch()
            z = torch.randn(batch_size, T, args.effective_shape).to(device)
            h = embedder(time, train_coeffs, final_index)
            h_hat = run_model(args, generator, z, times, device, z=True)
            x_real = recovery(h, obs)
            x_fake = recovery(h_hat, obs)
            y_fake = discriminator(x_fake, obs)
            y_real = discriminator(x_real, obs)
            loss_d = _loss_d2(y_real, y_fake)

            if loss_d.item() > 0.15:
                optimizer_d.zero_grad()
                loss_d.backward()
                optimizer_d.step()

            h = embedder(time, train_coeffs, final_index)
            x_tilde = recovery(h, obs)
            loss_e_t0 = _loss_e_t0(x_tilde, x)
            loss_e = _loss_e_0(loss_e_t0)
            optimizer_er.zero_grad()
            loss_e.backward()
            optimizer_er.step()

        if step % args.log_time == 0:  # maximum-likelihood step of the generator on the embeddings of real data
            x, train_coeffs = draw_batch()
            h = embedder(time, train_coeffs, final_index)
            if args.kinetic_energy is None:
                loss_s, loss = run_model(args, generator, h, times, device, z=False)
                optimizer_gs.zero_grad()
                loss_s.backward()
            else:
                loss_s, loss, reg_state = run_model(args, generator, h, times, device, z=False)
                optimizer_gs.zero_grad()
                (loss_s + reg_state).backward()
            optimizer_gs.step()

        x, train_coeffs = draw_batch()
        z = torch.randn(batch_size, T, args.effective_shape).to(device)
        h_hat = run_model(args, generator, z, times, device, z=True)
        x_hat = recovery(h_hat, obs)
        y_fake = discriminator(x_hat, obs)
        loss_g_u = _loss_g_u(y_fake)
        loss_g_v = _loss_g_v(x_hat, x)
        loss_g = _loss_g3(loss_g_u, loss_g_v)
        optimizer_gs.zero_grad()
        loss_g.backward()
        optimizer_gs.step()
        if step % 100 == 0:
            print(f"step: {step}/{args.max_steps}, loss_d: {loss_d.item():.4f}, loss_g_u: {loss_g_u.item():.4f}, "
                  f"loss_g_v: {loss_g_v.item():.4f}, loss_s: {loss_s.item():.4f}, "
                  f"loss_e_t0: {np.sqrt(loss_e_t0.item()):.4f}", flush=True)
    print("Finish Joint Training")


@torch.no_grad()
def generate(args, n, device, generator, recovery):
    """n windows in [0, 1] scale, generated in chunks (official test mode: eval(), CNF test tolerances)."""
    generator.eval()
    recovery.eval()
    T, out = args.seq_len, []
    time = torch.arange(T, dtype=torch.float32, device=device)
    for i in range(0, n, args.sample_batch_size):
        b = min(args.sample_batch_size, n - i)
        z = torch.randn(b, T, args.effective_shape).to(device)
        h_hat = run_model(args, generator, z, time[None, :, None].repeat(b, 1, 1), device, z=True)
        out.append(recovery(h_hat, torch.arange(T, dtype=torch.float32).repeat(b, 1)).cpu())
    return torch.cat(out).numpy()


def main():
    parser = parse_arguments()
    parser.add_argument("--data", type=str, required=True, choices=sorted(PRESETS))
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--name", type=str, default=None, help="output folder outputs/<name> (default gtgan_<data>_T<T>_s<seed>)")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--sample-batch-size", type=int, default=None, help="default 1000 for T <= 128, else 250")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=24)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--d_layer", type=int, default=2)
    parser.add_argument("--r_layer", type=int, default=2)
    parser.add_argument("--last_activation_r", type=str, default='sigmoid')
    parser.add_argument("--last_activation_d", type=str, default='identity')
    parser.add_argument("--log_time", type=int, default=2)
    parser.add_argument("--first_epoch", type=int, default=10000)
    parser.set_defaults(**PRESETS[parser.parse_known_args()[0].data])   # explicit flags still take precedence
    args = parser.parse_args()
    args.effective_shape = args.hidden_dim
    args.name = args.name or f"gtgan_{args.data}_T{args.seq_len}_s{args.seed}"
    args.sample_batch_size = args.sample_batch_size or (1000 if args.seq_len <= 128 else 250)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else "cpu")

    windows = load_windows(args.data, args.seq_len)
    print(f"{args.data}: {windows.shape[0]} windows of length {windows.shape[1]} with {windows.shape[2]} channels, "
          f"device {device}, settings {PRESETS[args.data]}", flush=True)
    input_size = windows.shape[2]
    hidden_size = args.hidden_dim
    num_layers = 3
    x_hidden = 48

    # official 'gtgan' configuration, built in the official order (the dummy supervisor is kept: its initialisation
    # draws from the random generator)
    ode_func = FinalTanh(input_size, hidden_size, hidden_size, num_layers)
    embedder = NeuralCDE(func=ode_func, input_channels=input_size,
                         hidden_channels=hidden_size, output_channels=hidden_size).to(device)
    recovery = Multi_Layer_ODENetwork(input_size=hidden_size, hidden_size=hidden_size, output_size=input_size, gru_input_size=hidden_size, x_hidden=x_hidden, num_layer=args.r_layer, last_activation=args.last_activation_r, delta_t=0.5).to(device)
    regularization_fns, regularization_coeffs = create_regularization_fns(args)
    generator = build_model_tabular_nonlinear(
        args, args.effective_shape, regularization_fns=regularization_fns,).to(device)
    set_cnf_options(args, generator)
    supervisor = Net(hidden_size, hidden_size,
                     hidden_size, num_layers - 1).to(device)
    discriminator = Multi_Layer_ODENetwork(input_size=input_size, hidden_size=hidden_size, output_size=1,
                                           gru_input_size=hidden_size, x_hidden=x_hidden, last_activation=args.last_activation_d, num_layer=args.d_layer, delta_t=0.5).to(device)

    train(args, windows, device, embedder, generator, supervisor, recovery, discriminator, args.gamma)
    generated = generate(args, args.num_samples, device, generator, recovery)

    # z-score both with the real windows' per-channel statistics (the four metrics are unaffected: evaluate.py min-max
    # scales both with the real data's range), so memorization distances are on the same scale as for the other models
    m = windows.mean((0, 1))
    s = np.array([windows[..., c].std() for c in range(input_size)])
    s[s == 0] = 1
    windows -= m
    windows /= s
    generated = ((generated - m) / s).astype(np.float32)
    out = HERE / "outputs" / args.name
    os.makedirs(out, exist_ok=True)
    np.save(out / "real_samples.npy", windows)
    np.save(out / "generated_samples.npy", generated)
    (out / "config.yaml").write_text(f"seed: {args.seed}\n")
    print(f"saved {generated.shape} generated and {windows.shape} real windows to {out}")


if __name__ == "__main__":
    main()
