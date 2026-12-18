# SPDX-FileCopyrightText: 2026 Franz Rohrhofer <frohrhofer@know-center.at>
# SPDX-License-Identifier: MIT
"""Figures of the paper, from the reference solution and the saved weights.

Creates in paper_figures/:
    setup_plate.{png,pdf}               problem setup (Fig. 1a)
    setup_signals.{png,pdf}             synthetic thermocouple signals (Fig. 1b)
    thermocouples_comparison.{png,pdf}  thermocouple signals of all steps (Fig. 3)
    weldline_comparison.{png,pdf}       temperature along the weld line (Fig. 4)
    fields_comparison.{png,pdf}         temperature fields of all steps (Fig. 5)
    appendix_learning_curves.{png,pdf}  learning curves of Step 1 (Fig. D1)
    appendix_fields_step{1,2,3}.{png,pdf}  fields of Steps 1 to 3 (Figs. D2 to D4)

Scenario k in config/ and results/ corresponds to Step k in the paper.

Usage (with the trained models in results/, e.g. those shipped with the code):
    python make_paper_figures.py
Fig. 1 only (no trained networks needed):
    python make_paper_figures.py --setup-only
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import load_config
from src.data_loader import DataLoader
from src.model import NeuralNet

STEPS = [
    ('Step 1: data', 'config/scenario_1_data.yaml', '#eb6834'),
    ('Step 2: data + PDE', 'config/scenario_2_data_pde.yaml', '#1baf7a'),
    ('Step 3: PDE + IC + BC', 'config/scenario_3_physics.yaml', '#2a78d6'),
]
# Each step has its own line style, so that the curves can be told apart in
# a black-and-white print as well. The reference is drawn as open grey
# circles (every n-th point only) in the background.
LINESTYLES = ['-', (0, (5, 2)), (0, (1, 1.2))]
LINEWIDTHS = [1.3, 1.3, 1.6]
REFERENCE_COLOR = '#222222'
REFERENCE_MARKERS = dict(ls='none', marker='o', ms=3.4, mfc='none',
                         mec='#8c8c8c', mew=0.8, zorder=1)
OUT = Path('paper_figures')

plt.rcParams.update({
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.8,
    'lines.linewidth': 1.4, 'font.size': 8, 'axes.titlesize': 8,
    'legend.fontsize': 7.5, 'savefig.dpi': 300,
})


def load_models():
    """DataLoader (shared) and one trained network per step."""
    data, models = None, []
    for _, file, _ in STEPS:
        config = load_config(file)
        configs = config['configs']
        if data is None:
            data = DataLoader(load_config(configs['problem']),
                              load_config(configs['thermocouples']),
                              file=configs['reference'], seed=config['seed'])
        hard_ic = config.get('constraints', {}).get('hard_ic', False)
        model = NeuralNet(load_config(configs['network']), data.problem,
                          hard_ic=hard_ic, verbose=False)
        state = torch.load(Path('results') / config['version'] / 'model.pt',
                           map_location='cpu')
        model.load_state_dict(state)
        model.eval()
        models.append(model)
    return data, models


def predict(model, X, batch_size=65536):
    X = torch.tensor(X, dtype=torch.float32)
    return np.concatenate([model.temperature(X[i:i + batch_size]).numpy()
                           for i in range(0, len(X), batch_size)])


def snapshot(data, model, t):
    X, T_ref = data.snapshot(t)
    return T_ref, predict(model, X).reshape(T_ref.shape)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)


def plate_axes(ax, show_x, show_y):
    ax.set_aspect('equal')
    ax.grid(False)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 25, 50])
    ax.tick_params(labelbottom=show_x, labelleft=show_y, length=2, pad=1.5)
    if show_x:
        ax.set_xlabel('x [mm]', labelpad=1)
    if show_y:
        ax.set_ylabel('y [mm]', labelpad=1)


def sensors(ax, data):
    for s in data.sensors:
        ax.plot(s['x'] * 1e3, s['y'] * 1e3, 'o' if s['role'] == 'train' else 's',
                ms=3, mfc='none', mec='white', mew=0.8)


def fields_comparison(data, models, t_field=6.0, t_errors=(2.0, 10.0)):
    """Row 1: prediction at t_field; rows 2-3: absolute error at t_errors."""
    x_mm, y_mm = data.x * 1e3, data.y * 1e3
    T_m, T0 = data.problem.T_melt, data.problem.T0
    times = (t_field,) + tuple(t_errors)
    res = [[snapshot(data, m, t) for t in times] for m in models]   # [step][time]

    T_max = max(np.max(res[k][0][1]) for k in range(3))
    T_max = max(T_max, np.max(res[0][0][0]))
    err = [[np.abs(res[k][r][1] - res[k][r][0]) for r in (1, 2)] for k in range(3)]
    e_max_12 = max(e.max() for k in (0, 1) for e in err[k])
    e_max_3 = max(e.max() for e in err[2])

    fig, axes = plt.subplots(3, 3, figsize=(7.2, 4.6), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.02, hspace=0.02)
    for k, (label, _, _) in enumerate(STEPS):
        T_ref, T_pred = res[k][0]
        ax = axes[0, k]
        im_T = ax.pcolormesh(x_mm, y_mm, T_pred, cmap='inferno', vmin=T0, vmax=T_max,
                             rasterized=True)
        if T_pred.max() > T_m:
            ax.contour(x_mm, y_mm, T_pred, [T_m], colors='cyan', linewidths=0.9)
        ax.contour(x_mm, y_mm, T_ref, [T_m], colors='white', linewidths=0.9,
                   linestyles='--')
        sensors(ax, data)
        ax.set_title(f'{label}\nprediction, t = {t_field:.0f} s', color='black')
        plate_axes(ax, False, k == 0)

        for r, t in enumerate(t_errors, start=1):
            e = err[k][r - 1]
            ax = axes[r, k]
            vmax = e_max_3 if k == 2 else e_max_12
            im = ax.pcolormesh(x_mm, y_mm, e, cmap='Reds', vmin=0, vmax=vmax,
                               rasterized=True)
            sensors_err(ax, data)
            ax.set_title(f'|error|, t = {t:.0f} s (max {e.max():.0f} K)')
            plate_axes(ax, r == 2, k == 0)
            if k == 2:
                im_e3 = im
            else:
                im_e12 = im

    fig.colorbar(im_T, ax=axes[0, :], label='T [K]', shrink=0.9, pad=0.01, aspect=12)
    fig.colorbar(im_e12, ax=axes[1:, 0:2], location='bottom', shrink=0.6,
                 label='|error| [K], Steps 1 and 2', pad=0.01, aspect=40)
    fig.colorbar(im_e3, ax=axes[1:, 2], location='bottom', shrink=0.9,
                 label='|error| [K], Step 3', pad=0.01, aspect=20)
    # The colorbar next to the top row only makes the constrained layout shift
    # that row slightly to the right. Align its panels with the rows below and
    # freeze the layout, so that the three columns line up exactly.
    fig.canvas.draw()
    for k in range(3):
        top, below = axes[0, k].get_position(), axes[1, k].get_position()
        axes[0, k].set_position([below.x0, top.y0, top.width, top.height])
    fig.set_layout_engine('none')
    save(fig, 'fields_comparison')


def sensors_err(ax, data):
    for s in data.sensors:
        ax.plot(s['x'] * 1e3, s['y'] * 1e3, 'o' if s['role'] == 'train' else 's',
                ms=3, mfc='none', mec='#555555', mew=0.7)


def weldline_comparison(data, models, times=(2.0, 6.0, 10.0)):
    """Temperature along the weld line at selected times."""
    j = int(np.argmin(np.abs(data.y - data.problem.y_s)))
    x_mm = data.x * 1e3
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True,
                             constrained_layout=True)
    for ax, t in zip(axes, times):
        T_ref = data.snapshot(t)[1]
        ax.plot(x_mm[::3], T_ref[j, ::3], label='reference', **REFERENCE_MARKERS)
        for (label, _, color), ls, lw, m in zip(STEPS, LINESTYLES, LINEWIDTHS, models):
            ax.plot(x_mm, snapshot(data, m, t)[1][j], c=color, ls=ls, lw=lw,
                    label=label, zorder=3)
        ax.axhline(data.problem.T_melt, c='#9a9a9a', lw=0.9, ls=':', zorder=2)
        ax.set(title=f't = {t:.0f} s', xlabel='x [mm]')
    axes[0].set_ylabel('T [K] at y = 25 mm')
    axes[0].text(1, data.problem.T_melt + 30, r'$T_m$', fontsize=7, color='#6a6a6a')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=4, frameon=False,
               handlelength=2.5)
    save(fig, 'weldline_comparison')


# Fig. 1 is drawn at its printed size (two subfigures of 0.48 \\textwidth,
# text width 5.15 in), so that LaTeX does not scale it down. Include the
# files with width=\\textwidth inside subfigures of width 0.48\\textwidth.
SETUP_SIZE = (2.47, 1.9)           # [in] width, height of each panel
# Font sizes match the printed size of Figs. 3 to 5 (drawn with 8 pt and
# 7.5 pt at 7.2 in width and scaled to the text width, i.e. about 5.6 pt and
# 5.2 pt in print).
SETUP_STYLE = {
    'font.family': 'DejaVu Sans',
    'font.size': 5.6, 'axes.titlesize': 5.6, 'axes.labelsize': 5.6,
    'xtick.labelsize': 5.6, 'ytick.labelsize': 5.6, 'legend.fontsize': 5.2,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'savefig.dpi': 300,
}
WELD_RED = '#b22222'
# Identical frame position in both panels [figure fractions], so that the
# two subfigures line up exactly; the frame has the shape of panel a.
SETUP_AXES = [0.20, 0.42, 0.77, 0.557]
SETUP_LEGEND = dict(loc='upper center', bbox_to_anchor=(0.42, -0.30), frameon=False,
                    handlelength=1.5, columnspacing=1.0, handletextpad=0.5,
                    labelspacing=0.35)
# Label positions in Fig. 1a: (dx, dy, ha, va) relative to the sensor [mm].
# As in the original figure, labels sit above right of the sensor, except
# where this would overlap another sensor, a label or the weld path.
SETUP_LABELS = {
    'TC3': (1.5, -1.8, 'left', 'top'), 'TC6': (1.5, -1.8, 'left', 'top'),
    'TC7': (2.5, 0.0, 'left', 'center'), 'TC9': (2.5, 0.0, 'left', 'center'),
    'TC10': (2.0, -2.5, 'left', 'top'),
}


def save_fixed(fig, name):
    """Like save(), but keeps the figure size (no tight bounding box)."""
    OUT.mkdir(exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}')
    plt.close(fig)


def setup_figure(data):
    """Problem setup (Fig. 1a) and synthetic thermocouple signals (Fig. 1b)."""
    p = data.problem
    L, W = p.L * 1e3, p.W * 1e3
    x0, ys = p.x0 * 1e3, p.y_s * 1e3
    x_end = x0 + p.v * p.t_end * 1e3

    with plt.style.context('default'), plt.rc_context(SETUP_STYLE):
        # ---- (a) plate, weld path and thermocouple positions ----
        fig = plt.figure(figsize=SETUP_SIZE)
        ax = fig.add_axes(SETUP_AXES)
        ax.add_patch(plt.Rectangle((0, 0), L, W, fc='#d9d9d9', ec='black',
                                   lw=1.0, zorder=0))
        # dimension arrows
        ax.annotate('', xy=(-4, W), xytext=(-4, 0),
                    arrowprops=dict(arrowstyle='<->', lw=0.6, shrinkA=0, shrinkB=0))
        ax.text(-8, W / 2, f'W = {W:.0f} mm', rotation=90, ha='center',
                va='center', fontsize=5.2)
        ax.annotate('', xy=(L, -4), xytext=(0, -4),
                    arrowprops=dict(arrowstyle='<->', lw=0.6, shrinkA=0, shrinkB=0))
        ax.text(L / 2, -5, f'L = {L:.0f} mm', ha='center', va='top', fontsize=5.2)
        # arc, weld path and travel direction
        ax.add_patch(plt.Circle((x0, ys), 2 * p.sigma * 1e3, fc='#f4b030',
                                ec=WELD_RED, lw=0.6, zorder=2))
        ax.plot([x0, x_end], [ys, ys], ls='--', c=WELD_RED, lw=1.0, zorder=3)
        ax.plot(x_end, ys, 'x', c=WELD_RED, ms=4.5, mew=1.2, zorder=3)
        ax.annotate('', xy=(x0 + 25, 42), xytext=(x0 + 6, 42),
                    arrowprops=dict(arrowstyle='-|>', color=WELD_RED, lw=0.8,
                                    mutation_scale=7))
        ax.text(x0 + 15.5, 44, f'v = {p.v * 1e3:.0f} mm/s', color=WELD_RED,
                ha='center', va='bottom', fontsize=5.2)
        # thermocouples
        for s in data.sensors:
            x, y = s['x'] * 1e3, s['y'] * 1e3
            if s['role'] == 'train':
                ax.plot(x, y, 'o', ms=4.2, mfc='cyan', mec='black', mew=0.9, zorder=4)
            else:
                ax.plot(x, y, 's', ms=4.2, mfc='none', mec='green', mew=0.9, zorder=4)
            dx, dy, ha, va = SETUP_LABELS.get(s['name'], (1.5, 1.5, 'left', 'bottom'))
            ax.text(x + dx, y + dy, s['name'], ha=ha, va=va, fontsize=5.2)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set(xlim=(-14, L + 4), ylim=(-11, W + 4), xlabel='x [mm]',
               ylabel='y [mm]', xticks=range(0, int(L) + 1, 20),
               yticks=range(-10, int(W) + 1, 10))
        handles = [
            plt.Line2D([], [], ls='--', c=WELD_RED, lw=1.0, label='weld path'),
            plt.matplotlib.patches.Patch(fc='#f4b030', ec=WELD_RED, lw=0.6,
                                         label=r'arc at $t=0$ (radius $2\sigma$)'),
            plt.Line2D([], [], ls='none', marker='x', c=WELD_RED, ms=4.5, mew=1.2,
                       label=f'arc at t = {p.t_end:.0f} s'),
            plt.Line2D([], [], ls='none', marker='o', ms=4.2, mfc='cyan', mec='black',
                       mew=0.9, label='thermocouples (train)'),
            plt.Line2D([], [], ls='none', marker='s', ms=4.2, mfc='none', mec='green',
                       mew=0.9, label='thermocouples (test)'),
        ]
        ax.legend(handles=handles, ncol=2, **SETUP_LEGEND)
        save_fixed(fig, 'setup_plate')

        # ---- (b) synthetic thermocouple signals ----
        fig = plt.figure(figsize=SETUP_SIZE)
        ax = fig.add_axes(SETUP_AXES)
        for s in data.sensors:
            t, T = data.thermocouple_signal(s['name'])
            ax.plot(t, T, lw=1.0, ls=':' if s['role'] == 'test' else '-',
                    label=f"{s['name']} ({s['role']})")
        ax.grid(True, color='#e0e0e0', lw=0.5)
        ax.set(xlabel='t [s]', ylabel='T [K]', xticks=range(0, 13, 2),
               yticks=range(400, 1401, 200))
        ax.legend(ncol=3, **SETUP_LEGEND)
        save_fixed(fig, 'setup_signals')


def thermocouples_comparison(data, models):
    """Signals of all thermocouples: reference and all steps.

    Training sensors first, the two held-out test sensors in the last column
    (shaded) together with their RMSE per step.
    """
    order = [s for s in data.sensors if s['role'] == 'train'][:4] \
        + [s for s in data.sensors if s['role'] == 'test'][:1] \
        + [s for s in data.sensors if s['role'] == 'train'][4:] \
        + [s for s in data.sensors if s['role'] == 'test'][1:]
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.4), sharex=True, sharey=True,
                             constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.01, hspace=0.03)
    for ax, s in zip(axes.flat, order):
        t, T_ref = data.thermocouple_signal(s['name'], noise=False)
        X = np.stack([np.full_like(t, s['x']), np.full_like(t, s['y']), t], axis=1)
        ax.plot(t[::5], T_ref[::5], label='reference', **REFERENCE_MARKERS)
        lines = []
        for (label, _, color), ls, lw, m in zip(STEPS, LINESTYLES, LINEWIDTHS, models):
            T_pred = predict(m, X).ravel()
            ax.plot(t, T_pred, c=color, ls=ls, lw=lw, label=label, zorder=3)
            lines.append((color, np.sqrt(np.mean((T_pred - T_ref)**2))))
        test = s['role'] == 'test'
        ax.set_title(f"{s['name']} ({s['role']})",
                     fontweight='bold' if test else 'normal', pad=3)
        if test:
            # RMSE per step in a free corner: lower right if the signal has a
            # peak and cools down (TC9), upper left if it rises late (TC10)
            ax.set_facecolor('#f4f4f4')
            ends_high = np.argmax(T_ref) < len(T_ref) - 5
            x0, ha = (0.97, 'right') if ends_high else (0.05, 'left')
            ax.text(x0, 0.04 if ends_high else 0.93, 'RMSE [K]', transform=ax.transAxes,
                    ha=ha, va='bottom' if ends_high else 'top', fontsize=6.5,
                    color='#444444')
            for i, (color, rmse) in enumerate(lines):
                y = 0.04 + 0.11 * (3 - i) if ends_high else 0.93 - 0.11 * (i + 1)
                ax.text(x0, y, f'{rmse:.1f}', transform=ax.transAxes, ha=ha,
                        va='bottom' if ends_high else 'top', fontsize=6.5,
                        color=color, fontweight='bold')
        ax.set_xticks([0, 4, 8, 12])
    for ax in axes[-1]:
        ax.set_xlabel('t [s]')
    for ax in axes[:, 0]:
        ax.set_ylabel('T [K]')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=4, frameon=False,
               handlelength=2.5)
    save(fig, 'thermocouples_comparison')


def load_data(scenario='config/scenario_3_physics.yaml'):
    """DataLoader alone, for figures that need no trained network."""
    config = load_config(scenario)
    configs = config['configs']
    return DataLoader(load_config(configs['problem']),
                      load_config(configs['thermocouples']),
                      file=configs['reference'], seed=config['seed'])


# ---------------- appendix figures (D1 to D4) ----------------

LOSS_COLORS = {'total': '#2a78d6', 'data': '#eb6834', 'pde': '#1baf7a',
               'ic': '#eda100', 'bc': '#e87ba4', 'test': '#008300'}


def appendix_learning_curves(step=0):
    """Loss terms (left) and RMSE against the reference (right) of one step.

    Same content as the learning curves written during training, but drawn at
    the size and in the style of Figs. 3 to 5 (Fig. D1 uses Step 1).
    """
    label, file, _ = STEPS[step]
    config = load_config(file)
    with open(Path('results') / config['version'] / 'log.json') as f:
        log = json.load(f)
    epochs = np.asarray(log['epoch'])
    active = [t for t in ('data', 'pde', 'ic', 'bc') if config['losses'][t] > 0]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2), constrained_layout=True)
    ax = axes[0]
    ax.plot(epochs, log['loss_train'], c=LOSS_COLORS['total'], label='total (weighted)')
    for term in ('data', 'pde', 'ic', 'bc'):
        if not np.any(np.asarray(log[f'loss_{term}']) > 0):
            continue                        # e.g. IC loss with hard IC
        on = term in active
        ax.plot(epochs, log[f'loss_{term}'], c=LOSS_COLORS[term], ls='-' if on else '--',
                lw=1.4 if on else 1.0, label=term + ('' if on else ' (monitor)'))
    ax.plot(epochs, log['loss_test'], c=LOSS_COLORS['test'], ls=':',
            label='test TCs (monitor)')
    ax.set(yscale='log', xlabel='epoch', ylabel='loss (non-dimensional)')

    ax = axes[1]
    ax.plot(epochs, log['rmse_val'], c=REFERENCE_COLOR)
    ax.set(yscale='log', xlabel='epoch', ylabel='RMSE against reference [K]')

    n_adam = config['training']['N_epochs']
    if config.get('lbfgs') and epochs.max() > n_adam:
        for ax in axes:
            ax.axvline(n_adam, c='#9a9a9a', lw=0.9, ls=':')
            ax.text(n_adam, 0.98, ' L-BFGS', transform=ax.get_xaxis_transform(),
                    va='top', fontsize=7, color='#6a6a6a')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=6, frameon=False,
               handlelength=2.5)
    save(fig, 'appendix_learning_curves')


def appendix_fields(data, models, times=(2.0, 6.0, 10.0)):
    """Reference, prediction and absolute error per step (Figs. D2 to D4)."""
    x_mm, y_mm = data.x * 1e3, data.y * 1e3
    T_m, T0 = data.problem.T_melt, data.problem.T0
    for k, ((label, _, _), model) in enumerate(zip(STEPS, models), start=1):
        res = [snapshot(data, model, t) for t in times]
        T_max = max(max(r.max(), p.max()) for r, p in res)
        errors = [np.abs(p - r) for r, p in res]
        e_max = max(e.max() for e in errors)

        fig, axes = plt.subplots(3, 3, figsize=(7.2, 4.6), constrained_layout=True)
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.02, hspace=0.02)
        for c, t in enumerate(times):
            for r, (field, name) in enumerate([(res[c][0], 'reference'),
                                               (res[c][1], 'prediction')]):
                ax = axes[r, c]
                im_T = ax.pcolormesh(x_mm, y_mm, field, cmap='inferno', vmin=T0,
                                     vmax=T_max, rasterized=True)
                if field.max() > T_m:
                    ax.contour(x_mm, y_mm, field, [T_m], colors='cyan', linewidths=0.9)
                sensors(ax, data)
                ax.set_title(f'{name}, t = {t:.0f} s')
                plate_axes(ax, False, c == 0)
            ax = axes[2, c]
            im_e = ax.pcolormesh(x_mm, y_mm, errors[c], cmap='Reds', vmin=0, vmax=e_max,
                                 rasterized=True)
            sensors_err(ax, data)
            ax.set_title(f'|error|, t = {t:.0f} s (max {errors[c].max():.0f} K)')
            plate_axes(ax, True, c == 0)
        fig.colorbar(im_T, ax=axes[:2, :], label='T [K]', shrink=0.9, pad=0.01, aspect=20)
        fig.colorbar(im_e, ax=axes[2, :], label='|error| [K]', shrink=0.9, pad=0.01,
                     aspect=10)
        save(fig, f'appendix_fields_step{k}')


if __name__ == '__main__':
    import sys
    if '--setup-only' in sys.argv:          # Fig. 1 needs no trained networks
        setup_figure(load_data())
        print(f"Figures written to {OUT}/")
        sys.exit()
    data, models = load_models()
    setup_figure(data)
    fields_comparison(data, models)
    weldline_comparison(data, models)
    thermocouples_comparison(data, models)
    appendix_learning_curves(step=0)
    appendix_fields(data, models)
    print(f"Figures written to {OUT}/")
