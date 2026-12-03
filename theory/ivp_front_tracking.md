# Front Tracking for the Scalar Initial Value Problem

Front tracking for the scalar Cauchy problem: algorithm, properties, existence and uniqueness. Sources: Gowda, *Conservation Laws* (notes), §1–2; Holden–Risebro, *Front Tracking for Hyperbolic Conservation Laws*, 2nd ed., §2.1–2.4 (cited as HR).


## 1. The initial value problem

Let $f:\mathbb R\to\mathbb R$ be locally Lipschitz. We seek $u:\mathbb R\times[0,\infty)\to\mathbb R$ with

$$
u_t + f(u)_x = 0, \qquad u(x,0)=u_0(x), \qquad x\in\mathbb R,\ t>0. \tag{1.1}
$$

Classical solutions develop discontinuities in finite time (characteristics cross), so (1.1) is read in the weak sense.

**Weak solution.** $u\in L^\infty_{\mathrm{loc}}$ is a weak solution if for every $\varphi\in C_c^1(\mathbb R\times[0,\infty))$

$$
\int_0^\infty\!\!\int_{\mathbb R} \big(u\,\varphi_t + f(u)\,\varphi_x\big)\,dx\,dt + \int_{\mathbb R} u_0\,\varphi(x,0)\,dx = 0. \tag{1.2}
$$

**Rankine–Hugoniot.** If $u$ is piecewise smooth with a jump from $u_l$ to $u_r$ along a curve $x=\gamma(t)$, then (1.2) forces

$$
\gamma'(t) = s = \frac{f(u_l)-f(u_r)}{u_l-u_r}. \tag{1.3}
$$

Weak solutions are not unique (Gowda, Example 3). An admissibility condition selects the physical one.

**Entropy conditions.**

* *Oleinik.* A discontinuity $(u_l,u_r)$ with speed $s$ is admissible if
$$
\frac{f(u)-f(u_l)}{u-u_l}\;\ge\; s\;\ge\;\frac{f(u)-f(u_r)}{u-u_r}\qquad\text{for all } u \text{ between } u_l \text{ and } u_r. \tag{1.4}
$$
Geometrically: for $u_l<u_r$ the graph of $f$ lies **above** the chord joining $(u_l,f(u_l))$ and $(u_r,f(u_r))$; for $u_l>u_r$ it lies **below**. For convex $f$ this reduces to Lax's condition $u_l>u_r$.

* *Kružkov.* With $\eta(u,k)=|u-k|$ and $q(u,k)=\operatorname{sign}(u-k)\,\big(f(u)-f(k)\big)$, $u$ is an **entropy solution** if for all $k\in\mathbb R$ and all $0\le\varphi\in C_c^1(\mathbb R\times[0,\infty))$
$$
\int_0^\infty\!\!\int_{\mathbb R}\big(|u-k|\,\varphi_t + q(u,k)\,\varphi_x\big)\,dx\,dt + \int_{\mathbb R}|u_0-k|\,\varphi(x,0)\,dx \;\ge\; 0. \tag{1.5}
$$
Taking $k\ge \sup|u|$ and $k\le-\sup|u|$ in (1.5) recovers (1.2), so an entropy solution is a weak solution. For piecewise smooth $u$, (1.5) holds if and only if every discontinuity satisfies (1.4) (Gowda §1; HR §2.1).

**Setting.** The model example is Burgers' flux $f(u)=u^2/2$, but nothing below uses convexity. Front tracking works with step data,
$$
u_0(x) = u^{(k)} \quad\text{for } x_k < x < x_{k+1},\qquad k=0,\dots,K, \quad x_0=-\infty,\ x_{K+1}=+\infty, \tag{1.6}
$$
with $K$ jumps. For the existence theorem we take general $u_0\in L^1(\mathbb R)\cap BV(\mathbb R)$ and set $M=\|u_0\|_{L^\infty}$.


## 2. Definitions for front tracking

**Flux grid.** Fix $\delta>0$ and the breakpoints $u_i = i\delta$, $i\in\mathbb Z$. Let $f_\delta$ be the continuous piecewise linear interpolant of $f$:
$$
f_\delta(u) = f(u_i) + \frac{f(u_{i+1})-f(u_i)}{\delta}\,(u-u_i),\qquad u\in[u_i,u_{i+1}]. \tag{2.1}
$$
On $[-M,M]$, $\|f_\delta\|_{\mathrm{Lip}}\le\|f\|_{\mathrm{Lip}}$ and $\|f-f_\delta\|_{L^\infty}\le \tfrac18\delta^2\|f''\|_{L^\infty}$.

**Grid data.** A step function (1.6) is *admissible for $\delta$* if every value $u^{(k)}$ is a breakpoint $u_i$.

**Envelopes.** For $a<b$, the *lower convex envelope* of $f_\delta$ on $[a,b]$ is
$$
\breve f_{[a,b]}(u) = \sup\{\,g(u) : g \text{ convex},\ g\le f_\delta \text{ on } [a,b]\,\},
$$
and the *upper concave envelope* $\hat f_{[a,b]}$ is the infimum of concave majorants. Both are piecewise linear, and their corners lie at breakpoints of $f_\delta$.

**Riemann problem.** Data $u_0=u_l$ for $x<0$, $u_0=u_r$ for $x>0$.

> **Lemma 2.1 (Riemann solution for $f_\delta$; HR Thm 2.2).** Let $u_l,u_r$ be breakpoints. If $u_l<u_r$, let $u_l=w_0<w_1<\dots<w_m=u_r$ be the corners of $\breve f_{[u_l,u_r]}$; if $u_l>u_r$, let $u_l=w_0>w_1>\dots>w_m=u_r$ be the corners of $\hat f_{[u_r,u_l]}$. Set
> $$ s_j = \frac{f_\delta(w_j)-f_\delta(w_{j-1})}{w_j-w_{j-1}},\qquad j=1,\dots,m. $$
> Then $s_1<s_2<\dots<s_m$, and
> $$ u(x,t)= w_0 \ (x<s_1t),\qquad u(x,t)=w_j\ (s_jt<x<s_{j+1}t),\qquad u(x,t)=w_m\ (x>s_mt) \tag{2.2}$$
> is the entropy solution for flux $f_\delta$.

*Proof sketch.* Take $u_l<u_r$. Convexity of the envelope makes the slopes $s_j$ strictly increasing, so the fan (2.2) is well ordered. Each jump $(w_{j-1},w_j)$ moves with the chord slope, so (1.3) holds. On $[w_{j-1},w_j]$ the envelope is the chord, and $f_\delta\ge$ envelope, so the graph lies above the chord: (1.4) holds. The case $u_l>u_r$ is the mirror image with "below". Each jump is admissible, so (1.5) holds. $\square$

Rarefactions for $f$ become *staircases* for $f_\delta$: a fan from $u_l$ to $u_r$ with $|u_r-u_l|/\delta$ steps. Shocks of $f$ stay single jumps.

**Front.** A *front* is a straight discontinuity $x = x_0 + s\,(t-t_0)$ separating constant states $u_l$ (left) and $u_r$ (right), with $s$ given by (1.3) for $f_\delta$. An *interaction* (collision) is a point where two or more adjacent fronts meet.


## 3. The front-tracking algorithm

Input: $\delta$, admissible step data (1.6), final time $T$.

1. **Initial fronts.** At each jump $x_k$ solve the Riemann problem $(u^{(k-1)},u^{(k)})$ by Lemma 2.1. Collect all fronts, ordered by position; at equal positions, by speed.
2. **Next collision.** For each adjacent pair (left front $\alpha$, right front $\beta$) with $s_\alpha>s_\beta$,
$$ t_{\alpha\beta} = t + \frac{x_\beta(t)-x_\alpha(t)}{s_\alpha-s_\beta}. $$
Let $t^* = \min t_{\alpha\beta}$. Pairs with $s_\alpha\le s_\beta$ never meet.
3. **Stop?** If no pair can collide, or $t^*>T$, move every front to time $T$ and stop.
4. **Interact.** At $t^*$, each group of fronts meeting at one point $x^*$ is replaced by the Riemann solution (Lemma 2.1) of (leftmost left state, rightmost right state), centred at $(x^*,t^*)$. Set $t=t^*$ and go to step 2.

Between collisions every front moves with constant speed, so the front-tracking function
$$
u^\delta(x,t) = u^{(0)} + \sum_{\text{fronts }\alpha}\big(u_{r,\alpha}-u_{l,\alpha}\big)\,H\big(x - x_\alpha(t)\big) \tag{3.1}
$$
is exact; there is no time step and no spatial grid. Two facts make step 4 well defined:

* States never leave the grid: Lemma 2.1 produces only breakpoints, so every Riemann problem in step 4 again has breakpoint data.
* Every Riemann solution is **monotone** between its two outer states (the $w_j$ are ordered).


## 4. Finiteness of fronts and interactions

> **Lemma 4.1 (HR Lemma 2.6).** For fixed $\delta$ and admissible step data with finitely many jumps, front tracking has finitely many interactions on $[0,\infty)$. Hence the number of fronts stays finite and the solution is determined for all $t$ by finitely many operations.

*Proof.* All states lie in $[-M,M]$ (by monotonicity of Riemann fans, §5). Let $Q$ be the number of linear pieces of $f_\delta$ on $[-M,M]$, so $Q = 2M/\delta$. For a front from $u_l$ to $u_r$ let its number of *segments* be $\ell = |u_r-u_l|/\delta$, the linear pieces of $f_\delta$ it spans. Define
$$
N(t)=\#\text{fronts at } t,\qquad L(t)=\sum_{\alpha}\ell_\alpha = \frac1\delta\sum_\alpha |u_{r,\alpha}-u_{l,\alpha}|,\qquad
\mathcal T(t)=Q\,L(t)+N(t).
$$
$\mathcal T$ is a non-negative integer. We show it decreases by at least $1$ at every interaction; then there are at most $\mathcal T(0)$ interactions.

Consider two colliding fronts $(u_l,u_m)$ and $(u_m,u_r)$, so the left speed exceeds the right speed. (Several simultaneous fronts are handled by applying the argument pairwise.)

*Case (a): $u_m$ between $u_l$ and $u_r$*, say $u_l<u_m<u_r$. Each front is a single envelope segment, so $f_\delta$ lies above both chords. The left chord is steeper than the right one, so the chord from $u_l$ to $u_r$ lies below both, and $f_\delta$ lies above it. Hence the envelope on $[u_l,u_r]$ is this single chord and the outcome is **one** front. $L$ is unchanged ($|u_r-u_l|=|u_m-u_l|+|u_r-u_m|$) and $N$ drops by $1$: $\Delta\mathcal T=-1$.

*Case (b): $u_m$ outside*, say $u_m<u_l<u_r$. Now $|u_r-u_l|<|u_m-u_l|+|u_r-u_m|$; both sides are multiples of $\delta$, so $L$ drops by at least $1$. The outcome has at most $|u_r-u_l|/\delta\le Q$ fronts, and two fronts disappear, so $N$ rises by at most $Q-2<Q$. Hence $\Delta\mathcal T\le -Q + (Q-2)<0$. The other orderings are symmetric. $\square$


## 5. Properties of the front-tracking solution

> **Proposition 5.1 (HR Cor. 2.8).** Let $u^\delta$ be the front-tracking solution with flux $f_\delta$ and admissible data $u_0^\delta$. Then for all $t\ge s\ge0$:
> 1. $u^\delta$ is the **entropy solution** of (1.1) with flux $f_\delta$, i.e. (1.5) holds with $q_\delta(u,k)=\operatorname{sign}(u-k)(f_\delta(u)-f_\delta(k))$.
> 2. *Maximum principle:* $\min u_0^\delta \le u^\delta(x,t)\le \max u_0^\delta$.
> 3. *TV bound:* $\mathrm{TV}\big(u^\delta(\cdot,t)\big)\le\mathrm{TV}(u_0^\delta)$.
> 4. *$L^1$-Lipschitz in time:* $\|u^\delta(\cdot,t)-u^\delta(\cdot,s)\|_{L^1}\le \|f\|_{\mathrm{Lip}}\,\mathrm{TV}(u_0^\delta)\,|t-s|$.
> 5. *Conservation:* if every front stays inside $[a,b]$ up to time $t$, then $\int_a^b u^\delta(x,t)\,dx=\int_a^b u_0^\delta\,dx + t\,\big(f_\delta(u^{(0)})-f_\delta(u^{(K)})\big)$.

*Proof.* (1) Between interactions $u^\delta$ is a collection of admissible fronts (Lemma 2.1). There are finitely many interactions (Lemma 4.1), so the $(x,t)$-plane splits into finitely many strips on which (1.5) holds; summing over strips and fronts gives (1.5) (HR Ex. 2.21).
(2), (3) Each interaction replaces a sequence of states by a monotone fan between its outer states. No new extremum appears, so the max and min cannot grow, and the variation across the collision point cannot increase.
(4) A front of jump $\Delta u$ with speed $|s|\le\|f_\delta\|_{\mathrm{Lip}}\le\|f\|_{\mathrm{Lip}}$ sweeps area $|s|\,|\Delta u|\,(t-s)$. Summing and using (3) gives the bound.
(5) Take $\varphi\to\mathbf 1_{[a,b]\times[0,t]}$ in (1.2); $u^\delta$ equals $u^{(0)}$ at $a$ and $u^{(K)}$ at $b$. $\square$


## 6. Existence: the limit $\delta\to0$

> **Theorem 6.1 (existence; HR Thm 2.14).** Let $u_0\in L^1\cap BV$ and $f$ be piecewise $C^2$. Then (1.1) has an entropy solution $u\in C\big([0,\infty);L^1_{\mathrm{loc}}(\mathbb R)\big)$, and the front-tracking solutions $u^\delta$ converge to it.

*Proof.*

**Step 1: data.** Choose step functions $u_0^\delta$ with values on the $\delta$-grid, finitely many jumps, and
$$
\|u_0^\delta-u_0\|_{L^1}\to0,\qquad \mathrm{TV}(u_0^\delta)\le\mathrm{TV}(u_0)+1,\qquad \|u_0^\delta\|_{L^\infty}\le M+\delta.
$$
(Average $u_0$ over a fine mesh, round each value to the nearest breakpoint, and set $u_0^\delta=0$ outside a large interval. Averaging and rounding do not increase TV; since $u_0\in L^1\cap BV$ tends to $0$ at $\pm\infty$, the truncation adds little TV and little $L^1$ error.)

**Step 2: uniform bounds.** By Proposition 5.1 the family $\{u^\delta\}$ satisfies, uniformly in $\delta$,
$$
\|u^\delta\|_{L^\infty}\le M+1,\qquad \mathrm{TV}\big(u^\delta(\cdot,t)\big)\le\mathrm{TV}(u_0)+1,\qquad \|u^\delta(t)-u^\delta(s)\|_{L^1}\le \|f\|_{\mathrm{Lip}}\big(\mathrm{TV}(u_0)+1\big)|t-s|.
$$

**Step 3: compactness.** For fixed $t$, bounded sets in $L^\infty\cap BV$ are compact in $L^1_{\mathrm{loc}}$ (Helly). Choose a subsequence $\delta_n\to0$ converging at all rational $t$ (diagonal argument). The uniform $L^1$-Lipschitz bound in $t$ extends convergence to all $t$, uniformly on $[0,T]$:
$$
u^{\delta_n}\to u \quad\text{in } C\big([0,T];L^1_{\mathrm{loc}}(\mathbb R)\big).
$$

**Step 4: the limit is an entropy solution.** Each $u^{\delta_n}$ satisfies (1.5) with flux $f_{\delta_n}$ and data $u_0^{\delta_n}$. Fix $k$ and $\varphi\ge0$ with support in $[-R,R]\times[0,T]$. As $n\to\infty$:

* $|u^{\delta_n}-k|\to|u-k|$ in $L^1(\operatorname{supp}\varphi)$, since $\big||a-k|-|b-k|\big|\le|a-b|$;
* $q_{\delta_n}(u^{\delta_n},k)\to q(u,k)$, since
$$
|q_{\delta}(a,k)-q(b,k)|\le |q_\delta(a,k)-q_\delta(b,k)| + |q_\delta(b,k)-q(b,k)| \le 2\|f\|_{\mathrm{Lip}}|a-b| + 2\|f_\delta-f\|_{L^\infty},
$$
and $\|f_\delta-f\|_{L^\infty}=O(\delta^2)$;
* $\int|u_0^{\delta_n}-k|\varphi(x,0)\,dx\to\int|u_0-k|\varphi(x,0)\,dx$ by Step 1.

Every term of (1.5) converges, and the inequality $\ge0$ survives the limit. So $u$ satisfies (1.5), hence is a weak entropy solution of (1.1).

**Step 5: whole family.** By uniqueness (§7) every subsequence has the same limit, so $u^\delta\to u$ as $\delta\to0$ without extracting subsequences. $\square$

*Remark.* HR avoid compactness: the stability estimate (7.3) shows directly that $\{u^\delta\}$ is Cauchy in $L^1$.


## 7. Uniqueness

> **Proposition 7.1 ($L^1$ contraction; HR Prop. 2.10).** Let $u,v$ be entropy solutions of (1.1) with the same flux $f$ and data $u_0,v_0\in L^1\cap L^\infty$. Then for all $t\ge0$
> $$ \|u(\cdot,t)-v(\cdot,t)\|_{L^1(\mathbb R)}\le\|u_0-v_0\|_{L^1(\mathbb R)}. \tag{7.1}$$

*Proof sketch (Kružkov doubling of variables).* Write (1.5) for $u(x,t)$ with $k=v(y,s)$, and for $v(y,s)$ with $k=u(x,t)$. Add, with test function $\varphi(x,t,y,s) = \psi\big(\tfrac{x+y}2,\tfrac{t+s}2\big)\,\omega_\varepsilon(x-y)\,\omega_\varepsilon(t-s)$, where $\omega_\varepsilon$ is a mollifier. The derivatives of $\omega_\varepsilon$ cancel by symmetry of $|u-v|$ and $q(u,v)$. Letting $\varepsilon\to0$ (HR Lemma 2.9) gives, in the sense of distributions,
$$
\partial_t|u-v| + \partial_x q(u,v)\le0. \tag{7.2}
$$
Integrate (7.2) over the trapezoid $\{a+Lt\le x\le b-Lt,\ 0\le t\le\tau\}$ with $L=\|f\|_{\mathrm{Lip}}$. Since $|q(u,v)|\le L|u-v|$, the flux through the slanted sides points inward, so
$$
\int_{a+L\tau}^{b-L\tau}|u-v|(x,\tau)\,dx\le\int_a^b|u_0-v_0|\,dx.
$$
Let $a\to-\infty$, $b\to\infty$. $\square$

> **Corollary 7.2 (uniqueness).** The entropy solution of (1.1) is unique: if $u_0=v_0$, then (7.1) gives $u=v$.

**Dependence on the flux.** HR also bound the effect of changing the flux (HR (2.79)): for entropy solutions $u$ (flux $f$, data $u_0$) and $v$ (flux $g$, data $v_0$),
$$
\|u(\cdot,t)-v(\cdot,t)\|_{L^1}\le\|u_0-v_0\|_{L^1}+t\,\|f-g\|_{\mathrm{Lip}}\min\{\mathrm{TV}(u_0),\mathrm{TV}(v_0)\}. \tag{7.3}
$$
With $g=f_\delta$, $v=u^\delta$, $v_0=u_0$ (grid data) and $\|f-f_\delta\|_{\mathrm{Lip}}=O(\delta)$ on $[-M,M]$, this gives $\|u(t)-u^\delta(t)\|_{L^1}=O(\delta\,t)$: front tracking is first order in $L^1$.

**Limits of the result.** (7.1) is a contraction, not an isometry: different data can merge into the same solution in finite time, so (1.1) is not backward unique. The contraction holds in $L^1$ only; $\|u-v\|_{L^\infty}$ can grow. Uniqueness holds only among Kružkov entropy solutions; without (1.5), rarefaction shocks are also weak solutions (Gowda, Example 3).
