# Finite Volume Schemes for the Scalar Initial Boundary Value Problem

Conservative finite volume schemes for a scalar conservation law on an interval: numerical fluxes, monotonicity, convergence, and a discrete boundary treatment. Source: Gowda, *Conservation Laws* (notes), §3 and §3.1–3.2 (cited as Gowda). The Holden–Risebro excerpt (Ch. 1–2) does not treat finite volume schemes. **Neither reference treats boundary conditions for nonlinear conservation laws.** §6 marks which statements about the boundary are proved here and which are conventions.


## 1. The problem

Let $f$ be convex and $C^1$. The model example is Burgers' flux, $f(u)=u^2/2$ with $f'(u)=u$. On $[a,b]$ we seek $u(x,t)$ with

$$
u_t + f(u)_x = 0,\quad a<x<b,\ t>0;\qquad u(x,0)=u_0(x);\qquad u(a,t)=g_a(t),\ u(b,t)=g_b(t)\ \text{(where admissible)}. \tag{1.1}
$$

For the Cauchy problem the entropy solution exists and is unique (Gowda §1; HR §2). On an interval a new issue appears. A characteristic carries its value along $x'=f'(u)$, so at $x=a$ it enters the domain only if $f'(u)>0$ there. If it leaves the domain, the value at $x=a$ is already decided by the interior, and prescribing $g_a$ would over-determine the problem. So boundary data can only be imposed "where characteristics enter". Making this precise for discontinuous solutions requires a boundary version of the Kružkov condition. That theory is not in the references, and this note does not use it.


## 2. Conservative finite volume schemes

**Mesh.** $N$ equal cells $I_j=(x_{j-1/2},x_{j+1/2})$, $h=(b-a)/N$, centres $x_j$. Time levels $t^n$ with steps $\Delta t^n$, ratio $\lambda^n=\Delta t^n/h$. $v_j^n$ approximates the cell average $\frac1h\int_{I_j}u(x,t^n)\,dx$.

**Conservative 3-point scheme** (Gowda (3.4) with $k=1$):

$$
v_j^{n+1} = v_j^n - \lambda\big(F_{j+1/2}^n - F_{j-1/2}^n\big),\qquad F_{j+1/2}^n = F(v_j^n,v_{j+1}^n). \tag{2.1}
$$

It is **consistent** if $F(v,v)=f(v)$ for all $v$ (Gowda (3.5)). Write $v_j^{n+1}=H(v_{j-1}^n,v_j^n,v_{j+1}^n)$.

Why the cell-average form: integrating $u_t+f(u)_x=0$ over $I_j\times(t^n,t^{n+1})$ gives exactly

$$
\int_{I_j}u(x,t^{n+1})\,dx = \int_{I_j}u(x,t^n)\,dx - \int_{t^n}^{t^{n+1}}\!\big(f(u(x_{j+1/2},t)) - f(u(x_{j-1/2},t))\big)\,dt,
$$

so (2.1) is exact if $F_{j+1/2}^n$ is the time average of the true flux across the edge. Each numerical flux below is a different approximation of that average.

> **Theorem 2.1 (Lax–Wendroff; Gowda Thm 4.1 in §3).** Let $v_h$ be the piecewise constant function of a conservative, consistent scheme, with $\lambda$ fixed as $h\to0$. If $\|v_{h_k}\|_{L^\infty}\le C$ and $v_{h_k}\to v$ in $L^1_{\rm loc}$ and a.e., then $v$ is a weak solution.

*Proof idea.* Multiply (2.1) by $\varphi(x_j,t^n)$ and sum by parts. The flux differences move onto differences of $\varphi$, which become $\varphi_x$ and $\varphi_t$ in the limit. Consistency turns $F$ into $f$. $\square$

Theorem 2.1 gives a *weak* solution, not the *entropy* solution. §5 shows that this gap is real.


## 3. The numerical fluxes

All three are in Gowda §3. Let $\theta$ be the minimum point of the convex flux ($\theta=0$ for Burgers).

**Godunov** (Gowda (3.13)–(3.17)). Treat $v^n$ as piecewise constant data. Solve the Riemann problem at each edge exactly, and average over the cell. If waves from neighbouring edges do not interact during $\Delta t$, the edge flux is $f(w_R(0;v_j,v_{j+1}))$, where $w_R(0;\cdot,\cdot)$ is the Riemann solution on the line $x/t=0$:

$$
F^G(u,v)=\begin{cases}\min_{w\in[u,v]}f(w), & u\le v,\\ \max_{w\in[v,u]}f(w), & u\ge v,\end{cases}
\qquad\text{convex } f:\ F^G(u,v)=\max\big(f(\max(u,\theta)),\,f(\min(v,\theta))\big). \tag{3.1}
$$

**Lax–Friedrichs** (Gowda (3.19)):
$\displaystyle F^{LF}(u,v)=\tfrac12\big(f(u)+f(v)\big)-\tfrac1{2\lambda}(v-u)$.
Then $v_j^{n+1}=\tfrac12(v_{j-1}^n+v_{j+1}^n)-\tfrac\lambda2\big(f(v_{j+1}^n)-f(v_{j-1}^n)\big)$. It is centred, not upwind.

**Lax–Wendroff** (Gowda (3.27)–(3.28)). Second-order Taylor expansion in $t$:
$\displaystyle F^{LW}(u,v)=\tfrac12\Big(f(u)+f(v)-\lambda f'\big(\tfrac{u+v}2\big)\big(f(v)-f(u)\big)\Big)$.

All three are conservative and consistent, so Theorem 2.1 applies to all of them.

**CFL condition.** Gowda (3.15) asks $\lambda\sup|f'|\le\tfrac12$ so that the edge Riemann waves cannot reach a neighbouring edge. For Godunov this is relaxed to $\lambda\sup|f'|\le1$, since a wave only needs to stay inside its own two cells. The monotonicity results below use

$$
\lambda\sup_j|f'(v_j^n)|\le 1. \tag{3.2}
$$

With varying $\lambda^n$, (3.2) is imposed at every step; the step size then adapts to the largest wave speed.

**Godunov at sonic edges** (Burgers). If every state at an edge has $f'\ge0$, Godunov gives $f(u)$; if $f'\le0$, it gives $f(v)$. At a transonic rarefaction ($u<0<v$) it gives $f(0)=0$, the flux of the fan on the edge. At a transonic shock ($u>0>v$) it gives $\max(f(u),f(v))$.


## 4. Monotone schemes converge to the entropy solution

**Definition** (Gowda §3.1). The scheme is *monotone* if $H$ is non-decreasing in each argument.

> **Proposition 4.1 (Gowda Prop. 3.2 and its converse).** If a conservative 3-point scheme is monotone, then $F(u,v)$ is non-decreasing in $u$ and non-increasing in $v$. Conversely, these two properties together with $\lambda\max_{w,z}\{|F(u,w)-F(v,w)|+|F(z,u)-F(z,v)|\}\le|u-v|$ make the scheme monotone. Godunov and Lax–Friedrichs are monotone under (3.2) (Gowda, examples after the definition).

*Check for LF.* $\partial H/\partial v_{j\pm1}=\tfrac12\mp\tfrac\lambda2 f'(v_{j\pm1})\ge0$ under (3.2), and $\partial H/\partial v_j=0$.
*Check for Godunov.* $F^G$ is a max/min of $f$ over an interval with endpoint $u$ or $v$, so it is non-decreasing in $u$ and non-increasing in $v$.

For a monotone, conservative, consistent scheme on $\mathbb Z$:

> **Lemma 4.2 ($\ell^\infty$ stability; Gowda Lemma 3.4).** $\min_{|l-j|\le1}v_l^n\le v_j^{n+1}\le\max_{|l-j|\le1}v_l^n$. Hence $\|v^{n+1}\|_\infty\le\|v^n\|_\infty$.

*Proof.* $H$ is monotone and $H(c,c,c)=c$ by consistency. Apply this with $c$ the min and the max of the three arguments. $\square$

> **Lemma 4.3 ($\ell^1$ contraction and TVD; Gowda Lemmas 3.5, 3.6).** $\|H_\Delta(u)-H_\Delta(v)\|_1\le\|u-v\|_1$. Taking $u_j=v_{j-1}$ gives $\mathrm{TV}(v^{n+1})\le\mathrm{TV}(v^n)$.

*Proof idea.* $H_\Delta$ preserves the sum (conservation) and the order (monotonicity). Crandall–Tartar (Gowda Lemma 3.3) turns these two properties into an $L^1$ contraction. $\square$

> **Discrete Kružkov inequality (Gowda, after Thm 3.8).** For every $l\in\mathbb R$,
> $|v_j^{n+1}-l|-|v_j^n-l|+\lambda\big(G_{j+1/2}^n-G_{j-1/2}^n\big)\le0$, with $G(u,v)=F(u\vee l,v\vee l)-F(u\wedge l,v\wedge l)$ consistent with $q(u,l)=\operatorname{sign}(u-l)(f(u)-f(l))$.

> **Corollary 4.4 (Gowda Cor. 3.9).** The solutions of a consistent, conservative, monotone scheme converge (whole family, $\lambda$ fixed) to the entropy solution.

*Proof.* Lemmas 4.2, 4.3 and the time estimate (Gowda Lemma 3.7) give the hypotheses of Gowda Thm 3.8. So a subsequence converges to a weak solution (Theorem 2.1). The discrete Kružkov inequality passes to the limit, so the limit is the entropy solution. The entropy solution is unique, so every subsequence has the same limit. $\square$

**No rate.** Gowda proves convergence but gives no rate. The Holden–Risebro chapter with error estimates is not in the excerpt. That monotone schemes are at most first-order accurate is a standard fact, but it is not proved in either reference.


## 5. Numerical viscosity, TVD, and entropy failure

**Viscous form** (Gowda (3.46)). Any 3-point scheme with Lipschitz flux can be written

$$
v_j^{n+1}=v_j^n-\tfrac\lambda2\big(f(v_{j+1})-f(v_{j-1})\big)+\tfrac12\big(Q_{j+1/2}\Delta v_{j+1/2}-Q_{j-1/2}\Delta v_{j-1/2}\big),\quad
Q_{j+1/2}=\lambda\,\frac{f(v_j)+f(v_{j+1})-2F_{j+1/2}}{\Delta v_{j+1/2}}.
$$

$Q$ measures how much each scheme diffuses compared with the centred, unstable scheme:

$$
\lambda|a|\ \le\ Q^{G}\ \le\ Q^{LF}=1,\qquad a=\frac{f(v_{j+1})-f(v_j)}{v_{j+1}-v_j} \quad\text{(Gowda, exercise, under (3.2))}, \tag{5.1}
$$

so LF is the more diffusive of the two monotone schemes. For Lax–Wendroff, $Q^{LW}=\lambda^2 f'\big(\tfrac{v_j+v_{j+1}}2\big)\,a$.

> **Harten (Gowda, Corollary in §3.2).** If $\lambda|a_{j+1/2}|\le Q_{j+1/2}\le1$ for all $j$, the scheme is TVD.

G and LF satisfy this under (3.2), so both are TVD (as Lemma 4.3 already gives). Lax–Wendroff does not: for Burgers $f'\big(\tfrac{v_j+v_{j+1}}2\big)=a$, so $Q^{LW}=(\lambda a)^2<\lambda|a|$ whenever $0<\lambda|a|<1$. Indeed Lax–Wendroff is not TVD: it creates new extrema near jumps.

**Lax–Wendroff fails at transonic rarefactions.** Take $v_j^0=-1$ for $j\le0$ and $+1$ for $j>0$ with Burgers' flux. At $(u,v)=(-1,1)$: $f(u)=f(v)=\tfrac12$ and $f'\big(\tfrac{u+v}2\big)=f'(0)=0$, so $F^{LW}=\tfrac12$ at every edge, every flux difference vanishes, and $v^n=v^0$ for all $n$. The scheme keeps a stationary **expansion shock**. That is a weak solution (Rankine–Hugoniot holds with $s=0$), so Theorem 2.1 is not violated, but it is not the entropy solution. In the viscous form this is $Q^{LW}=0$ at a jump with zero mean speed. This follows directly from (3.28). Lax–Wendroff is also not monotone, and near discontinuities it creates new extrema, so Lemma 4.2 does not hold for it.

*Size of the error.* The entropy solution is the fan $u=(x-1)/t$ on $|x-1|\le t$ (jump at $x=1$). The $L^1$ distance between the frozen step and the fan is $2\int_0^t\big(1-\tfrac st\big)\,ds=t$. So it grows linearly in $t$ and does not shrink as $h\to0$.

**Lax–Friedrichs odd–even decoupling.** $v_j^{n+1}$ depends only on $v_{j\pm1}^n$, not on $v_j^n$. Even and odd cells evolve almost independently, which produces a staircase in smooth regions. Because $Q^{LF}=1$, *every* step averages neighbours fully, whatever $\lambda$ is. A very short step therefore adds as much smearing as a full one. When steps must end at prescribed times, it is better to split each interval into equal steps than to finish with one short step.


## 6. A discrete boundary treatment (beyond the references)

**Ghost cells.** Add a cell $v_0^n$ left of $x=a$ and a cell $v_{N+1}^n$ right of $x=b$. Apply (2.1) for $j=1,\dots,N$, with $N+1$ edge fluxes $F_{1/2},\dots,F_{N+1/2}$.

**Boundary rule.**

$$
v_0^n=\begin{cases}g_a(t^n), & g_a \text{ given},\\ v_1^n, & \text{no data at } a;\end{cases}\qquad
v_{N+1}^n=\begin{cases}g_b(t^n), & g_b \text{ given},\\ v_N^n, & \text{no data at } b. \end{cases} \tag{6.1}
$$

The ghost value is always the given datum. The edge flux $F(g_a,v_1^n)$ then decides what enters. With Godunov's flux it is the flux of the Riemann problem $(g_a,v_1^n)$ along the wall $x=a$; only the waves of that Riemann problem with positive speed enter the domain.

**The solution need not take the boundary value.** A weaker reading of §1 would impose $g_a$ only if $f'(g_a)>0$ and otherwise copy $v_1$. That reading is wrong when the Riemann problem at the wall is transonic. Take $g_a=-1$ and $v_1=1$ for Burgers: $f'(g_a)<0$, yet the Riemann solution is a fan through $0$ whose right half enters the domain. The copy rule lets nothing enter; (6.1) lets the fan in.

**Boundary entropy condition (beyond the references).** The standard condition is due to Bardos, Le Roux and Nédélec (1979), and is not in Gowda or HR. With $\gamma u$ the trace of $u$ at $x=a$, it asks

$$
\operatorname{sign}(\gamma u-g_a)\,\big(f(\gamma u)-f(k)\big)\le 0\qquad\text{for all } k \text{ between } g_a \text{ and } \gamma u, \tag{6.2}
$$

and the mirror condition with $\ge$ at $x=b$. If $\gamma u\ne g_a$, the solution has a jump at the wall: in the vanishing viscosity limit $u_t+f(u)_x=\varepsilon u_{xx}$ this jump is a **boundary layer** of width $O(\varepsilon)$. For Burgers, checking (6.2) case by case at $x=a$ gives the admissible traces:
* $g_a\ge0$: $\gamma u=g_a$, or $\gamma u\le-g_a$. In the second case the shock from $g_a$ to $\gamma u$ has speed $\tfrac12(g_a+\gamma u)\le0$ and stays outside.
* $g_a<0$: any $\gamma u\le0$. The datum never enters; a fan from $g_a$ can raise the trace to $0$, not beyond.

That Godunov's boundary flux with (6.1) yields (6.2) in the limit is a known result, but it is not proved here.

* Copying the nearest cell where no data are given lets outgoing waves leave without reflection.
* No convergence theorem in the references covers (6.1).

**What is proved, from (2.1) alone.**

*Conservation with boundary fluxes.* Sum (2.1) over $j=1,\dots,N$; the interior fluxes telescope:

$$
h\sum_{j=1}^N v_j^{n+1} = h\sum_{j=1}^N v_j^n + \Delta t^n\big(F_{1/2}^n - F_{N+1/2}^n\big). \tag{6.3}
$$

So the discrete mass changes exactly by the net flux through the two ends. Caution: (6.3) holds for **any** numerical flux and **any** ghost values. It is a property of conservative form. It says nothing about whether the boundary condition is the right one.

*Maximum principle with boundary data.* Lemma 4.2 is a local statement about three cells, so it holds at $j=1$ and $j=N$ with the ghosts as neighbours. By induction, for a monotone scheme every $v_j^n$ lies between the smallest and largest of the initial cell averages and the boundary values actually imposed. Copied ghosts add no new values.

*TV.* Lemma 4.3 is a statement on $\mathbb Z$ and does not carry over: inflow can raise the total variation. For example, constant data with an inflow value different from the interior state has initial TV $0$ and positive TV later.


## 7. Model problems with exact solutions

Burgers' flux. In E–H every given boundary value is attained ($\gamma u=g$). In I and J it is not: the solution has a boundary layer.

**E. Rarefaction from the left boundary.** $[0,2]$, $u_0=1$, $g_a=\tfrac12$ ($f'(g_a)>0$), right end outflow. A fan from $\tfrac12$ to $1$ enters:
$u=\tfrac12$ for $x<t/2$, $u=x/t$ for $t/2\le x\le t$, $u=1$ for $x>t$.
There is no transonic state, so Godunov reduces to the upwind flux $f(u)$ at every edge (§3).

**F. Shock formation.** $[0,3]$, $u_0=1$ for $x<0.5$, $1-(x-0.5)$ on $[0.5,1.5]$, $0$ for $x>1.5$; $g_a=1$, right end outflow. For $t<1$: $u=1$ for $x<0.5+t$, $u=\frac{1.5-x}{1-t}$ on $[0.5+t,1.5]$, $u=0$ after. Characteristics from the ramp meet at $(x,t)=(1.5,1)$. After that, a shock from $1$ to $0$ moves with speed $\tfrac12$ along $x=1.5+\tfrac{t-1}2$.

**G. Shock entering from the right.** $[0,2]$, $u_0=0$, $g_b=-1$ ($f'(g_b)<0$), left end outflow ($f'(0)=0$: parallel characteristics). The shock from $0$ to $-1$ has speed $-\tfrac12$: $u=0$ for $x<2-t/2$, $u=-1$ after.

**H. Transonic rarefaction.** $[0,2]$, $u_0=-1$ for $x<1$, $+1$ for $x>1$, outflow at both ends. Entropy solution for $t\le1$: $u=-1$ for $x\le1-t$, $u=(x-1)/t$ between, $u=1$ for $x\ge1+t$. If $x=1$ is a cell edge, Lax–Wendroff keeps the initial step for all time (§5), at $L^1$ distance $t$ from the entropy solution. Godunov and Lax–Friedrichs converge by Corollary 4.4.

**What theory predicts for E–G.** The monotone schemes converge in $L^1$ by Corollary 4.4. The boundary rule (6.1) is outside that corollary, but the solutions reach the boundaries only as constant inflow or outflow states. Near the shocks of F and G, Lax–Wendroff is expected to overshoot, since it is neither monotone nor TVD. $L^\infty$ errors do not tend to zero at shocks for any of these schemes: a discrete shock keeps an $O(1)$ error in the few cells where it is smeared.

**I. Boundary value that cannot enter.** $[0,2]$, $u_0=-1$, $g_a=\tfrac12$, $g_b=-1$. The Riemann problem $(\tfrac12,-1)$ is a shock of speed $-\tfrac14<0$, so it never enters. The entropy solution is $u=-1$ for all $t$, with trace $\gamma u=-1\neq g_a$: a jump of size $\tfrac32$ at the wall, which satisfies (6.2). Godunov gives $F(\tfrac12,-1)=f(-1)$, so it reproduces $u=-1$ exactly. Lax–Friedrichs lets extra flux in at the wall and forms a numerical boundary layer a few cells wide. Its $L^1$ size is $O(h)$.

**J. Transonic fan entering at the wall.** $[0,2]$, $u_0=1$, $g_a=-1$, right end outflow. The Riemann problem $(-1,1)$ is a fan through $0$; its right half enters:
$u=x/t$ for $0<x<t$, $u=1$ for $x\ge t$, with trace $\gamma u=0\ne g_a$. This is the right half of H. Godunov gives $F(-1,v)=f(0)=0$ for $v\ge0$, so the fan enters. Lax–Wendroff gives $F(-1,1)=\tfrac12=f(1)$: nothing enters, and $u=1$ stays, at $L^1$ distance $t/2$ from the entropy solution. Lax–Friedrichs converges, by monotonicity, but with a numerical layer near the wall.
