import numpy as np
import matplotlib.pyplot as plt
import Poda_data as pd

block = 2

plt.rcParams['font.size'] = 16

fname = "/Users/max/UCLA/Research/Codes/Data/Poda2024/Database S1/all_data.mat"
path = "/Users/max/UCLA/Research/Codes"

m = pd.mat(fname)
print(m.data_keys)
print(m.scalar_keys)
print(m.metadata_keys)

# fix trial number
tno = 4
t_fs = 100

t_start = None   # float or None
duration = None  # float or None

if block != 2:
    if len(swarm_data := m.format_all_smooth_insects(tno, target_fs=t_fs, t_start=t_start, duration=duration)) == 0:
            raise ValueError("No valid insect sub-tracks found for this trial.")





if block == 2:
    fig, ax = plt.subplots(figsize=(6, 6))

    for tno in range(6):
        swarm_data = m.format_all_smooth_insects(tno, target_fs=t_fs, t_start=t_start, duration=duration)
        cos_va = []

        for insect in swarm_data:
            v = insect['v']
            a = insect['a']

            v_norm = np.linalg.norm(v, axis=1)
            a_norm = np.linalg.norm(a, axis=1)
            valid = (v_norm > 0) & (a_norm > 0)

            dot = np.sum(v[valid] * a[valid], axis=1)
            cos_theta = np.clip(dot / (v_norm[valid] * a_norm[valid]), -1.0, 1.0)
            cos_va.append(cos_theta)

        cos_va = np.concatenate(cos_va)
        
        ew = 0.025
        cos_edges = np.arange(-1.0, 1.0 + ew, ew)  # 0.05-wide bins
        h, _ = np.histogram(
                cos_va,
                bins=cos_edges,
                density=True,
            )

        ax.plot(cos_edges[:-1] + ew, h, lw=2)

    x = np.linspace(-1, 1, 100)
    sigma = np.cos(np.radians(90+25))
    ax.plot(x, np.exp(-x**2/(2 * sigma**2)) / np.sqrt(2*np.pi*sigma**2), 'k--', lw=2)
    ax.axhline(0.5, color='k', ls=':', lw=2.5)

    ax.set_xlabel(r"$\hat{v} \cdot \hat{a}$", fontsize=18)
    ax.set_ylabel("Probability density", fontsize=18)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(0.0, 1.3)
    
    plt.savefig(f"{path}/Figures/Poda_stats/vdota_prob_dist.png", dpi=800)
    
    plt.show()


if block == 1:

    max_activity = m.swarm_activity(swarm_data)
    print(max_activity.items())

    data_t_min = min(insect['t'][0] for insect in swarm_data)
    data_t_max = max(insect['t'][-1] for insect in swarm_data)

    t_buffer = 10 # s
    t_start = max(data_t_min, max_activity['peak_time_start'] - t_buffer)
    duration = max_activity['peak_time_end'] - max_activity['peak_time_start'] + 2.0 * t_buffer
    t_array = np.arange(t_start, t_start + duration + 1/t_fs, 1/t_fs) # time array for each step in selected range
    t_end = t_start + duration


    t_samples = []
    cos_va = []


    for insect in swarm_data:
        t_i = insect['t']
        mask = (t_i >= t_start) & (t_i <= t_end)
        if not np.any(mask):
            continue

        t_sub = t_i[mask]
        v = insect['v'][mask] # (M, 3)
        a = insect['a'][mask] # (M, 3)

        v_norm = np.linalg.norm(v, axis=1)
        a_norm = np.linalg.norm(a, axis=1)
        valid = (v_norm > 0) & (a_norm > 0)

        dot = np.sum(v[valid] * a[valid], axis=1)
        cos_theta = np.clip(dot / (v_norm[valid] * a_norm[valid]), -1.0, 1.0)

        t_samples.append(t_sub[valid])
        cos_va.append(cos_theta)

    t_samples = np.concatenate(t_samples)
    cos_va = np.concatenate(cos_va)

    dt_bin = 0.5  # seconds per time bin
    time_edges = np.arange(t_start, max(t_samples) + dt_bin, dt_bin)

    cos_edges = np.linspace(-1.0, 1.0, 41)  # 2/40 = 0.05-wide bins centered around 0
    h, xedges, yedges = np.histogram2d(t_samples, cos_va, bins=[time_edges, cos_edges])

    # Sum across cos_alpha bins (axis=1) to get total samples in each time bin
    col_totals = h.sum(axis=1, keepdims=True)

    # Divide safely so empty time slices become NaN (left white) instead of raising warnings
    h_norm = np.divide(h, col_totals, out=np.full_like(h, np.nan), where=col_totals > 0)

    # Mask exact zeros for empty cells to stay white like cmin=1 in hist2d
    h_norm[h_norm == 0] = np.nan

    fig, ax = plt.subplots(figsize=(10, 6))
    # transpose h_norm.T because pcolormesh expects shape (y, x)
    mesh = ax.pcolormesh(xedges, yedges, h_norm.T, cmap="Greys", shading="flat")

    cbar = fig.colorbar(mesh, ax=ax, pad=0.01)
    cbar.set_label("Fraction of active insects")

    # ax.axhline(0.0, color="r", ls="--", lw=1, label="Perpendicular")
    # ax.legend(loc="upper right")

    ax.set_xlabel("Time [s]")
    ax.set_ylabel(r"$\hat{v} \cdot \hat{a}$")

    # plt.savefig(f"{path}/Figures/Poda_stats/cosav_{tno+1}.png", dpi=800)

    plt.show()
