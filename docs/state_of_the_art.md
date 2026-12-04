# State of the art: uncertainty quantification for time series in predictive maintenance

*Scope.* This review covers methods that attach calibrated uncertainty to the outputs of AI models on time series: forecasts, remaining-useful-life (RUL) estimates and anomaly scores. It focuses on **conformal prediction (CP)** and on its use in predictive maintenance (PdM) of critical equipment such as railway point machines and track circuits. Every reference was checked against its publisher or arXiv record, and the bibliography is at the end.

---

## 1. Why uncertainty matters in railway PdM

A PdM model replaces a calendar ("inspect every N days") with a data-driven decision ("intervene before the predicted failure"). In a safety-critical system the decision needs more than a point estimate. A planner needs a statement of the form *"with probability at least 95 %, this point machine will operate correctly for at least L more days"*, and a monitoring centre needs alarms whose false-alarm rate is known in advance. Uncertainty enters at several levels:

* **aleatoric**: sensor noise, variability of operating conditions (temperature, traffic, load);
* **epistemic**: limited data, few failures, unseen degradation modes;
* **distribution shift**: seasons, maintenance actions, component replacement, sensor drift;
* **label noise**: maintenance logs are incomplete and their timestamps are approximate. Section 4 of the report shows a concrete example on MetroPT-3.

Fink et al. (2020) list uncertainty quantification among the main open challenges for deep learning in prognostics and health management (PHM).

## 2. Families of UQ methods

### 2.1 Probabilistic and Bayesian models
* **Gaussian processes** (Rasmussen & Williams, 2006): exact Bayesian inference for small data. Calibration depends on the kernel and noise model.
* **Bayesian neural networks**: variational inference (*Bayes by Backprop*, Blundell et al., 2015) and **MC dropout** (Gal & Ghahramani, 2016). Kendall & Gal (2017) combine epistemic MC-dropout variance with a heteroscedastic aleatoric head.
* **Deep ensembles** (Lakshminarayanan, Pritzel & Blundell, 2017): several independently trained networks with Gaussian heads, combined as a mixture. This is a strong practical baseline. Ovadia et al. (2019) found ensembles the most robust under dataset shift, but no method stayed calibrated under strong shift.
* **Probabilistic forecasters**: DeepAR (Salinas et al., 2020), Temporal Fusion Transformer quantile outputs (Lim et al., 2021).
* **Quantile regression** (Koenker & Bassett, 1978) with the pinball loss, used with gradient boosting or neural networks.
* **Post-hoc recalibration** of regressors (Kuleshov, Fenner & Ermon, 2018).

All of these are *model-based*: their intervals are only as reliable as the model's assumptions (likelihood, prior, approximate posterior), and none comes with a finite-sample guarantee. Seitzer et al. (2022) also document optimisation pitfalls of Gaussian negative log-likelihood training. In our C-MAPSS experiments the Gaussian intervals of MC dropout and deep ensembles under-cover on several subsets (see `REPORT.md`).

### 2.2 Conformal prediction
CP (Vovk, Gammerman & Shafer, 2005) wraps *any* predictor and returns prediction sets whose coverage holds in finite samples, assuming only that the data are **exchangeable**. Angelopoulos & Bates (2023) give an accessible introduction.

* **Split (inductive) CP** (Papadopoulos et al., 2002; Lei et al., 2018): calibrate the quantile of residuals on held-out data. It costs nothing at test time.
* **Adaptive intervals**: normalised scores $|y-\hat y|/\hat\sigma$ (locally adaptive CP), **CQR** (Romano, Patterson & Candès, 2019).
* **Data reuse**: jackknife+ and CV+ (Barber et al., 2021).
* **Conditional guarantees**: Mondrian / group-conditional CP (Vovk, 2012). Classification sets: APS (Romano, Sesia & Candès, 2020).
* **Outlier detection**: conformal p-values and their dependence structure (Bates et al., 2023). Valid combination of dependent p-values (Vovk & Wang, 2020).
* **Grouped / hierarchical data**: CDF pooling and subsampling for two-layer models (Dunn, Wasserman & Ramdas, 2023). This setting matches a *fleet* of assets.
* **Software**: PUNCC, developed within the DEEL project at IRT Saint Exupéry (Mendil, Mossina & Vigouroux, 2023), and MAPIE.

### 2.3 Conformal prediction beyond exchangeability, for time series
Time series violate exchangeability (temporal dependence, drift), and this is the main research front.

| Approach | Idea | Guarantee | Reference |
|---|---|---|---|
| Covariate-shift weighting | likelihood-ratio weights | exact if the ratio is known | Tibshirani et al. (2019) |
| NexCP | fixed weights favouring recent data | coverage gap bounded by weighted TV distances | Barber et al. (2023) |
| Robustness of split CP | concentration under mixing | approximate validity, small penalty | Oliveira et al. (2024) |
| Block / permutation methods | permutations of blocks | exact or approximate under weak dependence | Chernozhukov, Wüthrich & Zhu (2018) |
| **ACI** | online update of the level $\alpha_t$ | long-run coverage for *any* sequence | Gibbs & Candès (2021) |
| AgACI | expert aggregation over ACI step sizes | inherits ACI-type control | Zaffran et al. (2022) |
| DtACI | ACI with step sizes tuned online | adaptive regret + long-run coverage | Gibbs & Candès (2024) |
| SAOCP | strongly adaptive online learning | regret on every interval | Bhatnagar et al. (2023) |
| **Conformal PID** | quantile tracking + integral + scorecaster | long-run coverage | Angelopoulos, Candès & Tibshirani (2023) |
| EnbPI | bootstrap ensembles, leave-one-out residuals | approximate under mixing | Xu & Xie (2021) |
| SPCI | quantile regression on past residuals | approximate | Xu & Xie (2023) |
| CF-RNN | multi-horizon with Bonferroni | joint horizon coverage | Stankevičiūtė, Alaa & van der Schaar (2021) |
| CopulaCPTS | copula over horizons | joint horizon coverage | Sun & Yu (2024) |
| HopCPT | Hopfield retrieval of similar regimes | approximate | Auer et al. (2023) |

Two families of guarantees coexist: **marginal finite-sample coverage** under (weighted) exchangeability, and **long-run average coverage** for arbitrary (even adversarial) sequences (ACI, PID). The second family is attractive for monitoring, because it needs no stochastic assumption. It does not, however, control coverage at a given time. This trade-off is visible in our MetroPT-3 forecasting results: ACI and the quantile tracker have the narrowest band of weekly coverage.

## 3. UQ in prognostics and predictive maintenance

* **RUL benchmarks.** C-MAPSS (Saxena et al., 2008) is the standard benchmark. Common practice since Heimes (2008) is a piecewise-linear target capped at about 125–130 cycles, and convolutional models are a standard baseline (Li, Ding & Sun, 2018).
* **Conformal RUL.** Javanmardi & Hüllermeier (2023) conformalise CNN and gradient-boosting RUL predictors on C-MAPSS and study three CP algorithms. Two PdM-specific issues are, to our knowledge, rarely addressed explicitly:
  1. *fleet structure*: calibration windows from the same engine are dependent, and pooling them breaks the exchangeability argument;
  2. *asymmetric risk*: maintenance needs a **one-sided lower bound** on RUL. A two-sided interval wastes half of the error budget on over-estimating the remaining life.
* **Railway equipment.**
  * *Point machines*: fault diagnosis from current curves, e.g. the locally connected autoencoder and the open dataset Cu-3300 (Li et al., 2019). As of December 2026 that dataset is no longer available from the authors' GitHub account. Other work uses sound analysis (Lee et al., 2016).
  * *Track circuits*: neuro-fuzzy fault detection and diagnosis on a laboratory rig (Chen, Roberts & Weston, 2008).
  * *Rolling stock*: MetroPT (Davari et al., 2021; Veloso et al., 2022), real data from the air production unit of Porto metro trains, with failure reports. It is the largest public railway PdM dataset with real failures that we could access.
* **Gaps relevant to the internship** (and the CIFRE thesis that may follow):
  1. guarantees that respect **fleet / hierarchical structure** and **delayed, incomplete labels**;
  2. **false-alarm control** for monitoring streams, robust to temporal dependence;
  3. **adaptation to drift** (seasons, maintenance) without absorbing slowly developing faults into "normal";
  4. **multi-horizon / joint** guarantees for degradation trajectories;
  5. **embedded, explainable** deployment, in line with DEEL's dependability goals.

## 4. Positioning of this project

This repository implements and evaluates, on real railway data (MetroPT-3, MetroPT2) and on the standard RUL benchmark (C-MAPSS):

* split, normalised, CQR and Mondrian CP, plus a **unit-level (fleet) calibration** with a finite-sample proof (`docs/theory.md`, Theorems 3–4);
* **one-sided conformal lower bounds** on RUL;
* **online CP with delayed labels**: ACI with a new delayed-feedback bound (Proposition 6), quantile tracking, NexCP, rolling split;
* **conformal anomaly detection** with Vovk–Wang temporal aggregation, delayed-feedback recalibration, and alarm censoring with a deterministic inflation bound (Remark 8);
* comparisons against MC dropout, deep ensembles and raw quantile regression.

---

## References

* Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*, 16(4).
* Angelopoulos, A. N., Candès, E. J., & Tibshirani, R. J. (2023). Conformal PID control for time series prediction. *NeurIPS*.
* Auer, A., Gauch, M., Klotz, D., & Hochreiter, S. (2023). Conformal prediction for time series with modern Hopfield networks. *NeurIPS*.
* Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2021). Predictive inference with the jackknife+. *Annals of Statistics*, 49(1).
* Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. *Annals of Statistics*, 51(2).
* Bates, S., Candès, E., Lei, L., Romano, Y., & Sesia, M. (2023). Testing for outliers with conformal p-values. *Annals of Statistics*, 51(1).
* Bhatnagar, A., Wang, H., Xiong, C., & Bai, Y. (2023). Improved online conformal prediction via strongly adaptive online learning. *ICML*, PMLR 202.
* Blundell, C., Cornebise, J., Kavukcuoglu, K., & Wierstra, D. (2015). Weight uncertainty in neural networks. *ICML*.
* Chen, J., Roberts, C., & Weston, P. (2008). Fault detection and diagnosis for railway track circuits using neuro-fuzzy systems. *Control Engineering Practice*, 16, 585–596.
* Chernozhukov, V., Wüthrich, K., & Zhu, Y. (2018). Exact and robust conformal inference methods for predictive machine learning with dependent data. *COLT*.
* Davari, N., Veloso, B., Ribeiro, R. P., Pereira, P. M., & Gama, J. (2021). Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry. *IEEE DSAA*.
* Dunn, R., Wasserman, L., & Ramdas, A. (2023). Distribution-free prediction sets for two-layer hierarchical models. *Journal of the American Statistical Association*, 118(544), 2491–2502.
* Fink, O., Wang, Q., Svensén, M., Dersin, P., Lee, W.-J., & Ducoffe, M. (2020). Potential, challenges and future directions for deep learning in prognostics and health management applications. *Engineering Applications of Artificial Intelligence*, 92, 103678.
* Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing model uncertainty in deep learning. *ICML*.
* Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *NeurIPS*.
* Gibbs, I., & Candès, E. J. (2024). Conformal inference for online prediction with arbitrary distribution shifts. *JMLR*, 25(162).
* Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477).
* Heimes, F. O. (2008). Recurrent neural networks for remaining useful life estimation. *International Conference on Prognostics and Health Management (PHM)*.
* Javanmardi, A., & Hüllermeier, E. (2023). Conformal prediction intervals for remaining useful lifetime estimation. *International Journal of Prognostics and Health Management*, 14(2).
* Kendall, A., & Gal, Y. (2017). What uncertainties do we need in Bayesian deep learning for computer vision? *NeurIPS*.
* Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1).
* Kuleshov, V., Fenner, N., & Ermon, S. (2018). Accurate uncertainties for deep learning using calibrated regression. *ICML*.
* Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*.
* Lee, J., Choi, H., Park, D., Chung, Y., Kim, H.-Y., & Yoon, S. (2016). Fault detection and diagnosis of railway point machines by sound analysis. *Sensors*, 16(4), 549.
* Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *JASA*, 113(523).
* Li, X., Ding, Q., & Sun, J.-Q. (2018). Remaining useful life estimation in prognostics using deep convolution neural networks. *Reliability Engineering & System Safety*, 172.
* Li, Z., Yin, Z., Tang, T., & Gao, C. (2019). Fault diagnosis of railway point machines using the locally connected autoencoder. *Applied Sciences*, 9(23), 5139.
* Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal fusion transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4).
* Mendil, M., Mossina, L., & Vigouroux, D. (2023). PUNCC: a Python library for predictive uncertainty calibration and conformalization. *COPA*, PMLR 204.
* Oliveira, R. I., Orenstein, P., Ramos, T., & Romano, J. V. (2024). Split conformal prediction and non-exchangeable data. *JMLR*, 25(225).
* Ovadia, Y., et al. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS*.
* Papadopoulos, H., Proedrou, K., Vovk, V., & Gammerman, A. (2002). Inductive confidence machines for regression. *ECML*.
* Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
* Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *NeurIPS*.
* Romano, Y., Sesia, M., & Candès, E. (2020). Classification with valid and adaptive coverage. *NeurIPS*.
* Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). DeepAR: Probabilistic forecasting with autoregressive recurrent networks. *International Journal of Forecasting*, 36(3).
* Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *PHM 2008*.
* Seitzer, M., Tavakoli, A., Antic, D., & Martius, G. (2022). On the pitfalls of heteroscedastic uncertainty estimation with probabilistic neural networks. *ICLR*.
* Stankevičiūtė, K., Alaa, A. M., & van der Schaar, M. (2021). Conformal time-series forecasting. *NeurIPS*.
* Sun, S. H., & Yu, R. (2024). Copula conformal prediction for multi-step time series forecasting. *ICLR*.
* Tibshirani, R. J., Barber, R. F., Candès, E., & Ramdas, A. (2019). Conformal prediction under covariate shift. *NeurIPS*.
* Veloso, B., Ribeiro, R. P., Pereira, P. M., & Gama, J. (2022). The MetroPT dataset for predictive maintenance. *Scientific Data*, 9, 764.
* Vovk, V. (2012). Conditional validity of inductive conformal predictors. *ACML*, PMLR 25.
* Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
* Vovk, V., & Wang, R. (2020). Combining p-values via averaging. *Biometrika*, 107(4).
* Xu, C., & Xie, Y. (2021). Conformal prediction interval for dynamic time-series. *ICML*.
* Xu, C., & Xie, Y. (2023). Sequential predictive conformal inference for time series. *ICML*.
* Zaffran, M., Féron, O., Goude, Y., Josse, J., & Dieuleveut, A. (2022). Adaptive conformal predictions for time series. *ICML*.
