import numpy as np
import matplotlib.pyplot as plt

R_E = 6371.0  # 地球半径 (km)
h = 600.0     # LEO 轨道高度 (km)


def slant_range(elev_deg, h=h, R_E=R_E):
    """UE 到 LEO 卫星的斜距 (km)，elev_deg 为仰角（度）。"""
    eps = np.deg2rad(elev_deg)
    return np.sqrt((R_E + h) ** 2 - (R_E * np.cos(eps)) ** 2) - R_E * np.sin(eps)


if __name__ == "__main__":
    elev = np.linspace(0, 90, 361)
    d = slant_range(elev)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(elev, d, lw=2, label=f"h = {h:.0f} km")

    for e in (10, 30, 90):
        de = slant_range(e)
        ax.scatter(e, de, zorder=3)
        ax.annotate(f"ε={e}°, d={de:.0f} km", (e, de),
                    textcoords="offset points", xytext=(8, 8))

    ax.set_xlabel("Elevation angle ε (deg)")
    ax.set_ylabel("Slant range d (km)")
    ax.set_title("UE–LEO satellite slant range vs. elevation angle")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("slant_range_vs_elevation.png", dpi=150)
    plt.show()
