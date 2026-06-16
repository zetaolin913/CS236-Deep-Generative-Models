# VAE 知识脉络笔记

> 说明：本版使用标准 Markdown + LaTeX 数学公式格式。块级公式统一使用 `$$...$$`，行内公式使用 `$...$`，便于在 Typora、Obsidian、VS Code Markdown Preview Enhanced、Jupyter、Notion 等支持 LaTeX 的环境中显示。

---

## 1. 定义生成模型：引入 latent variable $z$

真实数据分布 $p(x)$ 很难直接建模，因此希望引入潜变量 $z$，通过一个较简单的条件生成过程来定义复杂的边缘分布 $p_\theta(x)$。

VAE 的基本生成过程为：

$$
z \sim p(z) = \mathcal{N}(0,I)
$$

$$
x \mid z \sim p_\theta(x \mid z) = \mathcal{N}\left(\mu_\theta(z), \Sigma_\theta(z)\right)
$$

其中：

- $p(z)$ 是 latent prior，通常设为标准多元正态分布；
- $p_\theta(x \mid z)$ 是 decoder / likelihood；
- $\mu_\theta(z)$ 和 $\Sigma_\theta(z)$ 由神经网络输出。

直观理解：先采样一个 latent code $z$，再由 decoder 根据 $z$ 定义一个关于图像 $x$ 的条件分布。

---

## 2. 从单个数据点出发：求 marginal likelihood

对单个观测样本 $x$，我们希望最大化它的 log-likelihood：

$$
\log p_\theta(x)
$$

由于 $z$ 是未观测变量，需要对 $z$ 求和或积分。

离散 $z$ 时：

$$
p_\theta(x)=\sum_z p_\theta(x,z)
$$

连续 $z$ 时：

$$
p_\theta(x)=\int p_\theta(x,z)\,dz
$$

又因为联合分布可以分解为：

$$
p_\theta(x,z)=p(z)p_\theta(x\mid z)
$$

所以连续情形下：

$$
p_\theta(x)=\int p(z)p_\theta(x\mid z)\,dz
$$

难点不在于 $p(z)$，因为 $p(z)=\mathcal{N}(0,I)$ 是我们人为设定的 prior；真正困难的是要对所有可能的 $z$ 积分，而 $p_\theta(x\mid z)$ 又由非线性神经网络定义，通常没有解析解。

---

## 3. Naive Monte Carlo 为什么不够？

一种直接想法是用 Monte Carlo 估计：

$$
p_\theta(x)=\int p_\theta(x,z)\,dz
$$

如果从某个简单分布，例如 uniform distribution，随机采样 $z$，大多数采到的 $z$ 对当前 $x$ 来说并不是合理的 latent completion，因此 $p_\theta(x,z)$ 很小。

结果是：

- 理论上可行；
- 实际上方差很大；
- 很难采到真正对当前 $x$ 有贡献的高概率 $z$。

因此需要更聪明的采样方式。

---

## 4. Importance Sampling：引入 proposal distribution $q(z)$

为了更有效地估计 $p_\theta(x)$，引入一个 proposal distribution $q(z)$：

$$
p_\theta(x)
=\int p_\theta(x,z)\,dz
=\int q(z)\frac{p_\theta(x,z)}{q(z)}\,dz
$$

于是：

$$
p_\theta(x)
=\mathbb{E}_{z\sim q(z)}\left[\frac{p_\theta(x,z)}{q(z)}\right]
$$

这里的 $q(z)$ 是针对当前固定样本 $x$ 选择的 proposal distribution。更精确地说，它应该写成 $q(z\mid x)$，但在单样本推导中常简写为 $q(z)$。

好的 $q(z)$ 应该更多采样那些在给定 $x$ 下合理的 latent variables，也就是希望它接近真实 posterior：

$$
p_\theta(z\mid x)
$$

但是训练中我们真正要优化的是：

$$
\log p_\theta(x)
$$

而不是 $p_\theta(x)$ 本身。

importance sampling 可以估计 $p_\theta(x)$，但直接对估计量取 log 并不能很好地得到可优化的 log-likelihood 目标，因为：

$$
\mathbb{E}[\log f(z)] \neq \log \mathbb{E}[f(z)]
$$

因此需要 Jensen 不等式。

---

## 5. Jensen 不等式得到 ELBO

从 importance sampling 的形式出发：

$$
p_\theta(x)=\mathbb{E}_{z\sim q(z)}\left[\frac{p_\theta(x,z)}{q(z)}\right]
$$

于是：

$$
\log p_\theta(x)
=
\log \mathbb{E}_{z\sim q(z)}\left[\frac{p_\theta(x,z)}{q(z)}\right]
$$

令：

$$
f(z)=\frac{p_\theta(x,z)}{q(z)}
$$

因为 $\log$ 是凹函数，由 Jensen 不等式：

$$
\log \mathbb{E}_{q(z)}[f(z)]
\geq
\mathbb{E}_{q(z)}[\log f(z)]
$$

所以：

$$
\log p_\theta(x)
\geq
\mathbb{E}_{q(z)}\left[
\log \frac{p_\theta(x,z)}{q(z)}
\right]
$$

右边称为 Evidence Lower Bound，简称 ELBO：

$$
\mathcal{L}(x;\theta,\phi)
=
\mathbb{E}_{q_\phi(z\mid x)}\left[
\log \frac{p_\theta(x,z)}{q_\phi(z\mid x)}
\right]
$$

因此：

$$
\log p_\theta(x) \geq \mathcal{L}(x;\theta,\phi)
$$

---

## 6. Variational Inference：用 $q_\phi(z\mid x)$ 近似真实 posterior

真实 posterior 为：

$$
p_\theta(z\mid x)
=
\frac{p_\theta(x,z)}{p_\theta(x)}
$$

由于 $p_\theta(x)$ 难算，所以 $p_\theta(z\mid x)$ 通常也难算。

因此引入一个 tractable approximate posterior：

$$
q_\phi(z\mid x)
$$

希望它近似真实 posterior：

$$
q_\phi(z\mid x) \approx p_\theta(z\mid x)
$$

这就是 variational inference 的核心思想。

---

## 7. Log-likelihood 与 ELBO 的分解

从 KL 散度定义出发：

$$
D_{\mathrm{KL}}\left(q(z)\|p_\theta(z\mid x)\right)
=
\sum_z q(z)\log \frac{q(z)}{p_\theta(z\mid x)}
$$

由 Bayes 公式：

$$
p_\theta(z\mid x)=\frac{p_\theta(x,z)}{p_\theta(x)}
$$

代入：

$$
D_{\mathrm{KL}}\left(q(z)\|p_\theta(z\mid x)\right)
=
\sum_z q(z)
\log \frac{q(z)p_\theta(x)}{p_\theta(x,z)}
$$

展开：

$$
D_{\mathrm{KL}}\left(q(z)\|p_\theta(z\mid x)\right)
=
\sum_z q(z)\log q(z)
+
\sum_z q(z)\log p_\theta(x)
-
\sum_z q(z)\log p_\theta(x,z)
$$

因为 $\log p_\theta(x)$ 与 $z$ 无关，且 $\sum_z q(z)=1$：

$$
\sum_z q(z)\log p_\theta(x)=\log p_\theta(x)
$$

所以：

$$
D_{\mathrm{KL}}\left(q(z)\|p_\theta(z\mid x)\right)
=
\log p_\theta(x)
+
\sum_z q(z)\log q(z)
-
\sum_z q(z)\log p_\theta(x,z)
$$

移项得到：

$$
\log p_\theta(x)
=
\sum_z q(z)\log p_\theta(x,z)
-
\sum_z q(z)\log q(z)
+
D_{\mathrm{KL}}\left(q(z)\|p_\theta(z\mid x)\right)
$$

也就是：

$$
\log p_\theta(x)
=
\mathcal{L}(x;\theta,\phi)
+
D_{\mathrm{KL}}\left(q_\phi(z\mid x)\|p_\theta(z\mid x)\right)
$$

其中：

$$
\mathcal{L}(x;\theta,\phi)
=
\mathbb{E}_{q_\phi(z\mid x)}\left[
\log \frac{p_\theta(x,z)}{q_\phi(z\mid x)}
\right]
$$

因为 KL 散度非负，所以 ELBO 是 log-likelihood 的下界。

并且，若：

$$
q_\phi(z\mid x)=p_\theta(z\mid x)
$$

则 KL 项为 0，ELBO 与真实 log-likelihood 相等。

---

## 8. Variational Learning：从单个样本推广到整个数据集

对整个数据集：

$$
D=\{x^1,x^2,\dots,x^M\}
$$

maximum likelihood 目标是：

$$
\max_\theta \sum_{i=1}^M \log p_\theta(x^i)
$$

由于每个样本都有自己的 posterior：

$$
p_\theta(z\mid x^i)
$$

所以每个样本理论上需要自己的 variational parameters：

$$
\phi^i
$$

于是 variational learning 的目标为：

$$
\max_{\theta,\phi^1,\dots,\phi^M}
\sum_{i=1}^M
\mathcal{L}(x^i;\theta,\phi^i)
$$

直观理解：

- $\theta$ 是所有样本共享的生成模型参数；
- $\phi^i$ 是第 $i$ 个样本自己的 approximate posterior 参数；
- 每个 $\phi^i$ 用来近似 $p_\theta(z\mid x^i)$。

问题是：这种方法需要为每个样本存储和优化一套 $\phi^i$，不适合大规模数据集，也不方便对新样本快速 inference。

---

## 9. Reparameterization Trick

VAE 中通常设定：

$$
q_\phi(z\mid x)=\mathcal{N}\left(\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x))\right)
$$

直接采样：

$$
z\sim q_\phi(z\mid x)
$$

会让采样过程依赖参数 $\phi$，不方便反向传播。

因此使用 reparameterization trick：

$$
\epsilon\sim \mathcal{N}(0,I)
$$

$$
z=\mu_\phi(x)+\sigma_\phi(x)\odot \epsilon
$$

其中 $\odot$ 表示逐元素乘法。

如果代码中 encoder 输出的是：

$$
\text{logvar}=\log \sigma_\phi^2(x)
$$

则：

$$
\sigma_\phi(x)=\exp\left(\frac{1}{2}\text{logvar}\right)
$$

代码对应形式：

```python
std = torch.exp(0.5 * logvar)
eps = torch.randn_like(std)
z = mu + eps * std
```

---

## 10. Amortized Inference：学习 encoder

原始 variational learning 中，每个样本都有自己的 $\phi^i$：

$$
x^i \mapsto \phi^i
$$

这有几个问题：

1. 数据集越大，需要维护的 $\phi^i$ 越多；
2. 每个样本都要单独优化 $\phi^i$，不利于扩展；
3. 对新样本 $x_{\mathrm{new}}$ 没有现成的 $\phi^{\mathrm{new}}$，需要重新优化。

Amortized inference 的想法是：学习一个共享函数 $f_\lambda$，直接从样本 $x^i$ 预测对应的 variational parameters：

$$
\phi^i=f_\lambda(x^i)
$$

于是：

$$
q(z;\phi^i)
\quad\Rightarrow\quad
q_\phi(z\mid x^i)
$$

这个共享函数 $f_\lambda$ 通常用神经网络实现，也就是 encoder。

因此 VAE 的训练可以写成：

$$
\max_{\theta,\phi}
\sum_{i=1}^M
\mathcal{L}(x^i;\theta,\phi)
$$

其中：

- encoder $q_\phi(z\mid x)$ 负责从 $x$ 推断 latent distribution；
- decoder $p_\theta(x\mid z)$ 负责从 $z$ 生成或重建 $x$。

---

## 11. ELBO 推导为 reconstruction term + KL term

从 ELBO 开始：

$$
\mathcal{L}(x;\theta,\phi)
=
\mathbb{E}_{q_\phi(z\mid x)}\left[
\log \frac{p_\theta(x,z)}{q_\phi(z\mid x)}
\right]
$$

利用联合分布分解：

$$
p_\theta(x,z)=p(z)p_\theta(x\mid z)
$$

代入：

$$
\mathcal{L}(x;\theta,\phi)
=
\mathbb{E}_{q_\phi(z\mid x)}\left[
\log \frac{p(z)p_\theta(x\mid z)}{q_\phi(z\mid x)}
\right]
$$

拆开 log：

$$
\mathcal{L}(x;\theta,\phi)
=
\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
+
\mathbb{E}_{q_\phi(z\mid x)}\left[
\log \frac{p(z)}{q_\phi(z\mid x)}
\right]
$$

第二项等于负 KL：

$$
\mathbb{E}_{q_\phi(z\mid x)}\left[
\log \frac{p(z)}{q_\phi(z\mid x)}
\right]
=
-D_{\mathrm{KL}}\left(q_\phi(z\mid x)\|p(z)\right)
$$

所以：

$$
\mathcal{L}(x;\theta,\phi)
=
\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
-
D_{\mathrm{KL}}\left(q_\phi(z\mid x)\|p(z)\right)
$$

这就是 VAE 的核心目标。

训练时通常最小化 negative ELBO：

$$
\mathrm{Loss}(x)=-\mathcal{L}(x;\theta,\phi)
$$

因此：

$$
\mathrm{Loss}(x)
=
-\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
+
D_{\mathrm{KL}}\left(q_\phi(z\mid x)\|p(z)\right)
$$

也就是：

$$
\mathrm{Loss}=\mathrm{ReconLoss}+\mathrm{KLLoss}
$$

---

## 12. Reconstruction Loss 的含义

第一项：

$$
-\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
$$

是 reconstruction loss。

如果假设：

$$
p_\theta(x\mid z)=\mathcal{N}(\mu_\theta(z),\sigma^2 I)
$$

则 negative log-likelihood 与 MSE 对应：

$$
\mathrm{ReconLoss}\approx \|x-\mu_\theta(z)\|^2
$$

如果假设：

$$
p_\theta(x\mid z)=\mathrm{Bernoulli}(\pi_\theta(z))
$$

则 negative log-likelihood 与 binary cross entropy 对应：

$$
\mathrm{ReconLoss}
=
-\sum_j\left[x_j\log \pi_j+(1-x_j)\log(1-\pi_j)\right]
$$

---

## 13. KL 项闭式解推导

设定：

$$
q_\phi(z\mid x)=\mathcal{N}(\mu,\operatorname{diag}(\sigma^2))
$$

$$
p(z)=\mathcal{N}(0,I)
$$

先从一维情形推导。令：

$$
q(z)=\mathcal{N}(\mu,\sigma^2)
$$

$$
p(z)=\mathcal{N}(0,1)
$$

KL 定义为：

$$
D_{\mathrm{KL}}(q\|p)
=
\mathbb{E}_{z\sim q}\left[\log q(z)-\log p(z)\right]
$$

一维高斯密度为：

$$
q(z)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(z-\mu)^2}{2\sigma^2}\right)
$$

$$
p(z)=\frac{1}{\sqrt{2\pi}}\exp\left(-\frac{z^2}{2}\right)
$$

因此：

$$
\log q(z)
=
-\frac{1}{2}\log(2\pi)
-\frac{1}{2}\log\sigma^2
-\frac{(z-\mu)^2}{2\sigma^2}
$$

$$
\log p(z)
=
-\frac{1}{2}\log(2\pi)
-\frac{z^2}{2}
$$

相减：

$$
\log q(z)-\log p(z)
=
-\frac{1}{2}\log\sigma^2
-\frac{(z-\mu)^2}{2\sigma^2}
+
\frac{z^2}{2}
$$

取 $q$ 下的期望：

$$
D_{\mathrm{KL}}(q\|p)
=
-\frac{1}{2}\log\sigma^2
-
\frac{1}{2\sigma^2}\mathbb{E}_q[(z-\mu)^2]
+
\frac{1}{2}\mathbb{E}_q[z^2]
$$

因为：

$$
\mathbb{E}_q[(z-\mu)^2]=\sigma^2
$$

以及：

$$
\mathbb{E}_q[z^2]=\operatorname{Var}(z)+\mathbb{E}[z]^2=\sigma^2+\mu^2
$$

所以：

$$
D_{\mathrm{KL}}(q\|p)
=
-\frac{1}{2}\log\sigma^2
-
\frac{1}{2}
+
\frac{1}{2}(\sigma^2+\mu^2)
$$

整理：

$$
D_{\mathrm{KL}}(q\|p)
=
\frac{1}{2}\left(\mu^2+\sigma^2-\log\sigma^2-1\right)
$$

高维对角 Gaussian 情形下，各维相加：

$$
D_{\mathrm{KL}}\left(q_\phi(z\mid x)\|p(z)\right)
=
\frac{1}{2}\sum_{j=1}^d
\left(
\mu_j^2+
\sigma_j^2-
\log\sigma_j^2-
1
\right)
$$

如果代码中使用：

$$
\text{logvar}_j=\log\sigma_j^2
$$

则：

$$
\sigma_j^2=\exp(\text{logvar}_j)
$$

所以 KL 项为：

$$
D_{\mathrm{KL}}
=
\frac{1}{2}\sum_{j=1}^d
\left(
\mu_j^2+
\exp(\text{logvar}_j)-
\text{logvar}_j-
1
\right)
$$

代码中常写成等价形式：

```python
kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
```

---

## 14. 实际 VAE 代码与概率模型的对应关系

典型 VAE 代码结构为：

```text
x
→ encoder
→ mu, logvar
→ reparameterization
→ z
→ decoder
→ x_hat
```

其中：

$$
\mu=\mu_\phi(x)
$$

$$
\text{logvar}=\log\sigma_\phi^2(x)
$$

它们是 approximate posterior 的参数：

$$
q_\phi(z\mid x)=\mathcal{N}\left(\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x))\right)
$$

而 decoder 输出的是 $p_\theta(x\mid z)$ 的参数。

如果 decoder likelihood 是 Gaussian，则 decoder 输出通常是：

$$
\mu_\theta(z)
$$

如果 decoder likelihood 是 Bernoulli，则 decoder 输出通常是：

$$
\pi_\theta(z)
$$

生成图像时，理论概率过程是：

$$
z\sim p(z)=\mathcal{N}(0,I)
$$

$$
x\sim p_\theta(x\mid z)
$$

但实际代码中常常直接使用 decoder 输出的均值或概率参数作为生成图像：

$$
\hat{x}=\mathbb{E}_{p_\theta(x\mid z)}[x]
$$

因此常见代码为：

```python
z = torch.randn(batch_size, latent_dim)
x_hat = decoder(z)
```

这里的 $x_{\mathrm{hat}}$ 通常是 $p_\theta(x\mid z)$ 的均值或概率，而不是再次从 $p_\theta(x\mid z)$ 显式采样得到的图像。

---

## 15. 总结

VAE 的完整逻辑可以概括为：

```text
定义生成模型 p(z)pθ(x|z)
        ↓
目标是最大化 log pθ(x)
        ↓
由于 pθ(x)=∫p(z)pθ(x|z)dz 难算
        ↓
引入 qφ(z|x) 近似真实 posterior pθ(z|x)
        ↓
用 Jensen 不等式得到 ELBO
        ↓
最大化 ELBO 代替直接最大化 log-likelihood
        ↓
ELBO = reconstruction term - KL term
        ↓
Loss = reconstruction loss + KL loss
        ↓
用 encoder 实现 qφ(z|x)，用 decoder 实现 pθ(x|z)
        ↓
用 reparameterization trick 实现可反向传播采样
```

一句话总结：

**VAE 用 encoder 学习近似后验 $q_\phi(z\mid x)$，用 decoder 定义生成分布 $p_\theta(x\mid z)$，通过最大化 ELBO 在 reconstruction 与 latent prior regularization 之间取得平衡。**
