# Theory notes: guarantees behind `railcp`

This note states the guarantees that the code relies on, each with a self-contained proof. Results 1, 2, 5 and 7 are classical. Results 3, 4 and 6 and the bound in Remark 8 are short derivations written for this project (adaptations to fleet data, delayed labels and contaminated calibration). Their proofs are given in full and they are also checked numerically in `tests/test_conformal.py`.

Notation: $S_1,\dots,S_n$ are calibration nonconformity scores, $S_{n+1}$ is the test score, and $\hat q_\alpha = S_{(\lceil (n+1)(1-\alpha)\rceil)}$ is the $\lceil (n+1)(1-\alpha)\rceil$-th smallest calibration score ($+\infty$ if that rank exceeds $n$). All probabilities are over the calibration and test data. The model that produces the scores is fitted on separate data and treated as fixed.

---

## 1. Split conformal prediction

**Lemma 1 (quantile lemma).** If $S_1,\dots,S_{n+1}$ are exchangeable, then $\mathbb P(S_{n+1} \le \hat q_\alpha) \ge 1-\alpha$. If the scores are almost surely distinct, also $\mathbb P(S_{n+1} \le \hat q_\alpha) \le 1-\alpha + \frac{1}{n+1}$.

*Proof.* Let $k=\lceil (n+1)(1-\alpha)\rceil$. If $k>n$ the bound is trivial. Otherwise $S_{n+1} \le \hat q_\alpha$ holds iff $S_{n+1}$ is among the $k$ smallest of the $n+1$ scores (ties broken in its favour). By exchangeability the rank of $S_{n+1}$ is uniform on $\{1,\dots,n+1\}$ (stochastically smaller with ties), so the probability is at least $k/(n+1) \ge 1-\alpha$. With distinct scores it equals $k/(n+1) < 1-\alpha+1/(n+1)$. $\square$

**Theorem 1 (split CP; Papadopoulos et al., 2002; Lei et al., 2018).** With $S = |Y-\hat\mu(X)|/\hat\sigma(X)$ the interval $\hat\mu(x) \pm \hat q_\alpha \hat\sigma(x)$ covers $Y_{n+1}$ with probability at least $1-\alpha$. The one-sided scores $S=(\hat\mu(X)-Y)/\hat\sigma(X)$ give the lower bound $L(x)=\hat\mu(x)-\hat q_\alpha\hat\sigma(x)$ with $\mathbb P(Y_{n+1}\ge L(X_{n+1}))\ge 1-\alpha$. *Proof:* Lemma 1 applied to these scores. $\square$

**Theorem 2 (CQR; Romano, Patterson & Candès, 2019).** For any quantile model $(\hat q_{lo},\hat q_{hi})$ and score $S=\max(\hat q_{lo}(X)-Y,\;Y-\hat q_{hi}(X))$, the interval $[\hat q_{lo}(x)-\hat q_\alpha,\;\hat q_{hi}(x)+\hat q_\alpha]$ has coverage at least $1-\alpha$. *Proof:* $Y\in$ interval $\iff S\le\hat q_\alpha$; apply Lemma 1. $\square$

**Group-conditional (Mondrian) CP (Vovk, 2012).** If a group label $G=g(X)$ depends only on test-time information and the quantile is computed from calibration points with the same label, then $\mathbb P(Y_{n+1}\in C(X_{n+1})\mid G_{n+1}=g)\ge 1-\alpha$ for every $g$. This follows from Lemma 1 applied within the group, conditionally on the group sizes.

---

## 2. Fleet data: unit-level (hierarchical) calibration

In predictive maintenance the calibration data are many windows from a *few assets* (engines, point machines). Windows of the same asset are strongly dependent, and long-lived assets contribute far more windows than short-lived ones. Pooling all windows is therefore not justified by Lemma 1. Our tests build a fleet where pooled split CP visibly under-covers (`test_unit_level_calibration_valid_where_pooling_fails`).

**Setting.** Assets $i=1,\dots,n+1$. Asset $i$ has $m_i\ge 1$ windows with scores $S_{i1},\dots,S_{im_i}$. Let $F_i(s)=\frac1{m_i}\sum_j \mathbf 1\{S_{ij}\le s\}$ be its empirical score CDF. Assume the assets are exchangeable: the random elements $(m_i,(S_{ij})_j)$, $i=1,\dots,n+1$, form an exchangeable sequence. The test point is a window $J$ of asset $n+1$ drawn uniformly at random from its life, independently of everything else, so $\mathbb P(S_{n+1,J}\le s\mid \text{data})=F_{n+1}(s)$.

**Theorem 3 (unit-level split CP).** Let
$$\hat q=\inf\Big\{s:\ \sum_{i=1}^{n}F_i(s)\ \ge\ (1-\alpha)(n+1)\Big\},$$
the weighted conformal quantile that gives weight $1/m_i$ to each window of asset $i$ and weight $1$ to $+\infty$ (`ScoreCalibrator(..., units=ids)`). Then $\mathbb P(S_{n+1,J}\le\hat q)\ge 1-\alpha$.

*Proof.* Define the symmetric quantity $q^*=\inf\{s:\sum_{i=1}^{n+1}F_i(s)\ge(1-\alpha)(n+1)\}$. Since $F_{n+1}\ge 0$, any $s$ satisfying the condition defining $\hat q$ also satisfies the condition defining $q^*$, so $q^*\le\hat q$. CDFs are right-continuous, so $\frac1{n+1}\sum_{i=1}^{n+1}F_i(q^*)\ge 1-\alpha$. Because $q^*$ is a symmetric function of the exchangeable assets, $\mathbb E[F_i(q^*)]$ does not depend on $i$. Therefore
$$\mathbb P(S_{n+1,J}\le\hat q)=\mathbb E[F_{n+1}(\hat q)]\ \ge\ \mathbb E[F_{n+1}(q^*)]=\mathbb E\Big[\tfrac1{n+1}\textstyle\sum_{i}F_i(q^*)\Big]\ \ge\ 1-\alpha.\qquad\square$$

The construction is in the spirit of the CDF-pooling approach of Dunn, Wasserman & Ramdas (2023) for two-layer hierarchical models. The $+1$ mass that makes it valid in finite samples is the same device as in split CP.

**Theorem 4 (unit-level Mondrian CP).** Let $b(\cdot)$ be a bin computed from test-time information (for example the *predicted* RUL). Let $m_i^b$ be the number of windows of asset $i$ in bin $b$, $w_i=m_i^b/m_i\in[0,1]$, and $F_i^b$ the empirical CDF of those windows. Define
$$\hat q_b=\inf\Big\{s:\ \sum_{i=1}^{n}w_iF_i^b(s)\ \ge\ (1-\alpha)\Big(\sum_{i=1}^{n}w_i+1\Big)\Big\}$$
(weight $1/m_i$ on every window of asset $i$ in bin $b$, test weight $1$). Then $\mathbb P(S_{n+1,J}\le\hat q_b\mid b(J)=b)\ge1-\alpha$.

*Proof.* $\mathbb P(S\le q,\ b(J)=b\mid\text{data})=w_{n+1}F^b_{n+1}(q)$ and $\mathbb P(b(J)=b)=\mathbb E[w_{n+1}]$. Let $q^*$ be the symmetric version with all $n+1$ assets and right-hand side $(1-\alpha)\sum_{i=1}^{n+1}w_i$. Since $w_{n+1}\le 1$, the condition defining $\hat q_b$ implies the one defining $q^*$, so $q^*\le\hat q_b$. By exchangeability, $\mathbb E[w_{n+1}F_{n+1}^b(q^*)]=\frac1{n+1}\mathbb E[\sum_iw_iF_i^b(q^*)]\ge\frac{1-\alpha}{n+1}\mathbb E[\sum_iw_i]=(1-\alpha)\mathbb E[w_{n+1}]$. Divide by $\mathbb E[w_{n+1}]$. $\square$

**Remark (the price of Theorem 4).** Because the test asset's weight $w_{n+1}$ is unknown, it is bounded by $1$. The quantile $\hat q_b$ is therefore finite only if $\sum_i w_i\ge(1-\alpha)/\alpha$, i.e. at least $9$ *engine-equivalents* in bin $b$ at $\alpha=0.1$ and $19$ at $\alpha=0.05$. An engine that spends 15 % of its windows in the bin "predicted RUL $<30$" contributes $0.15$ to it. On FD001 the 30 calibration engines give this bin $4.4$ engine-equivalents and the bins $[30,60)$ and $[60,90)$ $3.8$ and $3.1$, so the honest answer is an unbounded interval for every engine predicted below 90 cycles. This is what the experiments observe on FD001 and FD003 (49 % and 57 % of the official test engines get an unbounded interval). FD004, with 75 calibration engines and 8.5 to 9.1 engine-equivalents in these bins, sits at the threshold (27 % unbounded); FD002, with 78 engines and 9.8 to 11.6, gets bounded intervals. Group-conditional guarantees at the asset level need many assets per group. A practical remedy is coarser bins or more calibration assets, not a smaller test weight, which would void the guarantee.

**Remark (capped targets).** RUL models are usually trained on $\min(\mathrm{RUL},c)$ with $c=125$. A lower bound valid for the capped target is automatically valid for the true RUL: $\mathbb P(\mathrm{RUL}\ge L)\ge\mathbb P(\min(\mathrm{RUL},c)\ge L)\ge1-\alpha$. In the experiments we calibrate the lower bound directly on the true RUL of the calibration engines. This is also covered by Theorem 3, and it gives a tighter bound.

**What the guarantee does not cover.** The official C-MAPSS test engines are truncated at points chosen by NASA, not uniformly over their life. Theorem 3 is exact for the protocol E3 of `experiments/cmapss_evaluate.py` (random engine, uniform window). Results on the official test set are therefore empirical checks, not consequences of the theorem.

---

## 3. Online calibration with delayed labels

A forecast of horizon $h$ issued at step $t$ can only be scored at step $t+h$. Let $d\ge0$ be this delay. Write $\mathrm{err}_t=\mathbf 1\{Y_t\notin C_t\}$.

**Proposition 5 (ACI; Gibbs & Candès, 2021).** For $d=0$, the update $\alpha_{t+1}=\alpha_t+\gamma(\alpha-\mathrm{err}_t)$, with $C_t$ the conformal interval at level $\alpha_t$ (the whole line if $\alpha_t\le0$, empty if $\alpha_t\ge1$), satisfies, for *any* data sequence,
$\big|\frac1T\sum_{t=1}^T\mathrm{err}_t-\alpha\big|\le\frac{\max(\alpha_1,1-\alpha_1)+\gamma}{\gamma T}.$

**Proposition 6 (ACI with delayed feedback).** With delay $d$, the update $\alpha_{t+1}=\alpha_t+\gamma(\alpha-\mathrm{err}_{t-d})$ for $t>d$ (and $\alpha_{t+1}=\alpha_t$ for $t\le d$), with $\alpha_1\in(0,1)$, satisfies for any data sequence
$$\Big|\frac1{T-d}\sum_{s=1}^{T-d}\mathrm{err}_s-\alpha\Big|\ \le\ \frac{\max(\alpha_1,1-\alpha_1)+(d+1)\gamma}{\gamma\,(T-d)}.$$

*Proof.* (i) *Boundedness.* Each update changes $\alpha_t$ by less than $\gamma$ in absolute value. A decrease at step $t$ requires $\mathrm{err}_{t-d}=1$, hence $\alpha_{t-d}>0$, since an interval with $\alpha\le0$ is the whole line and never errs. Between $t-d$ and $t+1$ there are at most $d+1$ updates, so $\alpha_{t+1}>\alpha_{t-d}-(d+1)\gamma>-(d+1)\gamma$. If no decrease happens, $\alpha_{t+1}\ge\alpha_t$. By induction, $\alpha_t>-(d+1)\gamma$ for all $t$. Symmetrically, an increase requires $\mathrm{err}_{t-d}=0$, hence $\alpha_{t-d}<1$, and $\alpha_t<1+(d+1)\gamma$. Combined with $\alpha_{d+1}=\alpha_1$, this gives $|\alpha_{T+1}-\alpha_1|\le\max(\alpha_1,1-\alpha_1)+(d+1)\gamma$. (ii) *Telescoping.* $\alpha_{T+1}-\alpha_{d+1}=\gamma\sum_{t=d+1}^T(\alpha-\mathrm{err}_{t-d})=\gamma\sum_{s=1}^{T-d}(\alpha-\mathrm{err}_s)$. Divide by $\gamma(T-d)$. $\square$

With $d=0$, Proposition 6 recovers Proposition 5. The cost of the delay is an additive $d/(T-d)$ in the bound.

**Proposition 7 (online quantile tracking; P-control of Angelopoulos, Candès & Tibshirani, 2023).** Let the scores satisfy $0\le S_t\le B$. The update $q_{t+1}=q_t+\eta(\mathrm{err}_t-\alpha)$, with $\mathrm{err}_t=\mathbf 1\{S_t>q_t\}$ and $q_1\in[0,B]$, gives $\big|\frac1T\sum_t\mathrm{err}_t-\alpha\big|\le\frac{B+\eta}{\eta T}$.

*Proof.* If $q_t>B$ then $\mathrm{err}_t=0$, so $q$ decreases. An increase (by $\eta(1-\alpha)$) needs $S_t>q_t$, hence $q_t<B$. So $q_t<B+\eta(1-\alpha)$ throughout. Similarly, a decrease (by $\eta\alpha$) needs $q_t\ge S_t\ge0$, so $q_t\ge-\eta\alpha$. The range has length $B+\eta$, and telescoping as above concludes. $\square$

With a delay $d$, the same argument gives $(B+(d+1)\eta)/(\eta(T-d))$. Our implementation also offers a scale-adaptive step $\eta_t=\mathrm{lr}\cdot\max(\text{recent scores})$, as recommended in practice by Angelopoulos et al. Proposition 7 is stated for a constant $\eta$.

**Non-exchangeable split CP (Barber et al., 2023).** With fixed weights $w_i\in[0,1]$ on past scores and weight 1 on the test point, the weighted quantile gives coverage at least $1-\alpha-\sum_i\tilde w_i\,d_{TV}(R(Z),R(Z^i))$, where $\tilde w_i=w_i/(1+\sum_jw_j)$ and $Z^i$ is the data with points $i$ and $n+1$ swapped. Geometric weights $\rho^{\text{age}}$ make the penalty small when the distribution drifts slowly. Oliveira et al. (2024) show that plain split CP also stays approximately valid for many mixing (non-exchangeable) processes.

---

## 4. Anomaly detection with false-alarm control

**Proposition 8 (conformal p-values; e.g. Bates et al., 2023).** If the test score is exchangeable with the calibration scores of normal data, then $p=\frac{1+\#\{i:S_i\ge S_{n+1}\}}{n+1}$ satisfies $\mathbb P(p\le u)\le u$ for all $u\in[0,1]$. Alarming when $p\le\alpha$ gives a false-alarm probability of at most $\alpha$ per decision, whatever the detector. *Proof:* Lemma 1. $\square$

**Proposition 9 (Vovk & Wang, 2020).** If $p_1,\dots,p_K$ are p-values with *arbitrary* dependence, then $\min(1,\frac2K\sum_kp_k)$ is a p-value. We use it to smooth alarms over the last $K=6$ ten-minute windows (one hour). Consecutive windows are strongly dependent, so Fisher-type combinations would be invalid here; this one is not.

**Remark 8 (recalibration and censoring).** Under drift, the most recent normal data are the most relevant calibration data, but labels ("this window was normal") only arrive after a delay. `recalibrated_conformal_pvalues` uses scores from $[t-\delta-W,\,t-\delta]$ and removes windows close to *reported* failures, once those reports exist. Maintenance logs are incomplete, so it can additionally *censor* windows near alarms.

Censoring removes high scores from the calibration set, which makes p-values smaller. The effect is bounded deterministically. Let $C$ be the uncensored calibration set ($|C|=n$), $C'\subset C$ with $r$ points removed, and $p,p'$ the corresponding p-values of a test score $s$. Then $\#\{c\in C':c\ge s\}\ge\#\{c\in C:c\ge s\}-r$ and $|C'|+1\le n+1$, so
$$p'(s)\ \ge\ p(s)-\frac{r}{n+1}.$$
Hence, if the uncensored p-value is valid, $\mathbb P(p'\le\alpha)\le\alpha+\rho$, where $\rho$ bounds the censored fraction $r/(n+1)$ of the calibration window. Under the null, $\rho$ is of the order of the alarm rate. In practice it is observable, so the inflation can be monitored. This is the price paid for not absorbing unreported failures into the definition of "normal".
