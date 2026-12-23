# Mathematical & Physical Implementation Specification

## 1. Directed Hydrological Graph Operator
From resampled MERIT Hydro D8 flow direction `dir` on grid $V$, construct sparse directed edge set $E = \{(u \to v)\}$ where pixel $u$ drains directly into neighbor $v$, weighted by log-transformed upstream drainage area $w_{uv} = \(\text{upa}_v) / Z$:
- Downstream message passing: $H^{(l+1)} = \sigma\left(H^{(l)} W_0 + \tilde{A}_{\text{down}} H^{(l)} W_{\text{down}} + \tilde{A}_{\text{up}} H^{(l)} W_{\text{up}}\right)$
- Hydraulic Connectivity Monotonicity Loss ($\mathcal{L}_{\text{mono}}$):
  For connected edge $(u \to v)$ within the same local drainage catchment where bare-earth elevation $z_v \le z_u$ and $\text{HAND}_v \le \text{HAND}_u$:
  $$\mathcal{L}_{\text{mono}} = \frac{1}{\vert{}E_{\text{valid}}\vert{}} \sum_{(u \to v) \in E_{\text{valid}}} \max\left(0, \; p_u - p_v - \tau_{\text{elev}}(z_u - z_v)\right)$$
  where $p_u, p_v \in [0, 1]$ are predicted inundation probabilities. This penalizes non-physical isolated upstream water pixels disconnected from downstream floodways unless impounded by local terrain depressions.

## 2. Antecedent Runoff Prior & Arid False-Positive Penalty ($\mathcal{L}_{\text{arid}}$)
Dry smooth sand and bare soil exhibit specular low SAR backscatter ($\sigma^0_{\text{VV}} \le -18\text{ dB}$). Define pixel-level non-runoff susceptibility weight:
$$\alpha_i = \text{sigmoid}\left(\gamma_1 (0.20 - \text{SM}_{\text{pct}, i})\right) \cdot \text{sigmoid}\left(\gamma_2 (\text{HAND}_i - 15.0)\right)$$
where $\text{SM}_{\text{pct}, i} \in [0, 1]$ is the 30-day antecedent ERA5-Land soil moisture percentile and $\text{HAND}_i$ is height above nearest drainage in meters. Penalize high predicted flood probability in arid non-runoff upland zones:
$$\mathcal{L}_{\text{arid}} = \frac{1}{N} \sum_{i=1}^{N} \alpha_i \cdot p_i^2 \cdot \mathbb{I}(\text{JRC\_perm\_water}_i = 0)$$

## 3. Water-Cloud Canopy Attenuation Gating
Incorporate pre-flood MODIS LAI into multimodal fusion attention:
- Optical trustworthiness decays under cloud/shadow probability $c_i$;
- C-band SAR open-water sensitivity decays exponentially with canopy optical depth proxy $\tau_c \propto \text{LAI}_i / \cos\theta_{\text{inc}}$, shifting reliance toward double-bounce polarization ratio ($\text{VV}/\text{VH}$), spatial context, and hydrological graph propagation when $\text{LAI}_i \ge 2.5$.

## 4. Total Objective
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE+Dice}} + \lambda_1 \mathcal{L}_{\text{mono}} + \lambda_2 \mathcal{L}_{\text{arid}}$$
Tune $(\lambda_1, \lambda_2)$ on the geographic validation split and report sensitivity grid in Supplementary Information.
