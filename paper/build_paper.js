const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, ImageRun,
  AlignmentType, Table, TableRow, TableCell, WidthType, ShadingType,
  BorderStyle, PageBreak
} = require("docx");

const PROJECT_ROOT = path.resolve(__dirname, "..");
const FIG = path.join(PROJECT_ROOT, "figures");

function h1(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 300, after: 150 } });
}
function h2(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 250, after: 120 } });
}
function p(text, opts = {}) {
  return new Paragraph({
    children: [new TextRun({ text, ...opts })],
    spacing: { after: 160 },
    alignment: AlignmentType.JUSTIFIED,
  });
}
function pRuns(runs) {
  return new Paragraph({ children: runs, spacing: { after: 160 }, alignment: AlignmentType.JUSTIFIED });
}
function bullet(text) {
  return new Paragraph({ text, bullet: { level: 0 }, spacing: { after: 80 } });
}
function caption(text) {
  return new Paragraph({
    children: [new TextRun({ text, italics: true, size: 20 })],
    alignment: AlignmentType.CENTER,
    spacing: { after: 300 },
  });
}
function figure(path, widthPx, heightPx, captionText) {
  const data = fs.readFileSync(path);
  return [
    new Paragraph({
      children: [new ImageRun({ data, transformation: { width: widthPx, height: heightPx }, type: "png" })],
      alignment: AlignmentType.CENTER,
      spacing: { before: 200, after: 80 },
    }),
    caption(captionText),
  ];
}

function eqBlock(text) {
  return new Paragraph({
    children: [new TextRun({ text, italics: true })],
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 120 },
  });
}

function simpleTable(headers, rows) {
  const colWidth = 9000 / headers.length;
  const headerCells = headers.map(htxt => new TableCell({
    width: { size: colWidth, type: WidthType.DXA },
    shading: { type: ShadingType.CLEAR, fill: "D9D9D9" },
    children: [new Paragraph({ children: [new TextRun({ text: htxt, bold: true })] })],
  }));
  const dataRows = rows.map(r => new TableRow({
    children: r.map(cell => new TableCell({
      width: { size: colWidth, type: WidthType.DXA },
      children: [new Paragraph({ text: String(cell) })],
    })),
  }));
  return new Table({
    width: { size: 9000, type: WidthType.DXA },
    columnWidths: headers.map(() => colWidth),
    rows: [new TableRow({ children: headerCells, tableHeader: true }), ...dataRows],
  });
}

const doc = new Document({
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 } } },
    children: [
      new Paragraph({
        children: [new TextRun({ text: "Adaptive Loss-Weighting Strategies for Physics-Informed Neural Networks on a Stiff Reaction-Diffusion Benchmark", bold: true, size: 32 })],
        alignment: AlignmentType.CENTER,
        spacing: { after: 200 },
      }),
      new Paragraph({
        children: [new TextRun({ text: "A Comparative Study on the 1D Allen–Cahn Equation", italics: true, size: 24 })],
        alignment: AlignmentType.CENTER,
        spacing: { after: 200 },
      }),
      new Paragraph({
        children: [new TextRun({ text: "Alman", size: 22 })],
        alignment: AlignmentType.CENTER,
        spacing: { after: 400 },
      }),

      h1("Abstract"),
      p("Physics-informed neural networks (PINNs) approximate solutions to partial differential equations (PDEs) by embedding residual, initial-condition (IC), and boundary-condition (BC) constraints directly into a neural network's training loss. A well-documented failure mode of vanilla PINNs is that the relative scale of these loss terms' gradients can differ by orders of magnitude, causing optimization to satisfy whichever term dominates while ignoring the rest — a pathology that is especially severe on stiff or multiscale PDEs. This project implements and empirically compares four loss-weighting strategies on the one-dimensional Allen-Cahn equation, a canonical stiff benchmark exhibiting sharp phase-transition dynamics: (1) a vanilla baseline with fixed equal weights, (2) heuristic gradient-norm balancing, (3) fully self-adaptive per-collocation-point weights trained via a min-max objective (SA-PINN), and (4) self-adaptive weighting combined with residual-based adaptive resampling (RAD). Each method is trained from three random seeds and evaluated against a finite-difference reference solution. We find that gradient-norm balancing modestly improves mean accuracy and reduces failure severity relative to the vanilla baseline, while the self-adaptive methods — in the configuration and training budget used here — underperform both simpler alternatives and exhibit training instabilities. We report all quantitative results, including this negative finding for self-adaptive weighting, and discuss why per-point min-max weighting appears sensitive to its own optimization hyperparameters in ways that are not yet well characterized in the literature. A follow-up stiffness sweep across five further eps values (spanning three additional orders of magnitude) found PINN accuracy to be essentially flat with respect to eps -- a result we trace to a saturation effect in the ground-truth solution itself, driven by slow escape from an unstable equilibrium near the domain center, rather than to any property of the weighting methods. We present this as a concrete, checkable lesson for constructing stiffness-based PINN benchmarks: the nominal stiffness parameter and the regression target's actual numerical difficulty can silently decouple depending on the initial condition and time horizon chosen."),

      h1("1. Introduction"),
      p("Physics-informed neural networks (Raissi, Perdikaris, and Karniadakis, 2019) reformulate the solution of a PDE as a supervised learning problem: a neural network u_theta(x,t) is trained so that (i) it satisfies the governing PDE at randomly sampled interior \"collocation\" points, via automatic differentiation of the network output, and (ii) it matches the prescribed initial and boundary data. The total training objective is a weighted sum of these terms."),
      p("A substantial body of follow-up work has documented that vanilla PINNs frequently fail to train on stiff, multiscale, or convection-dominated systems, even when the network has ample capacity to represent the true solution (Wang, Teng, and Perdikaris, 2021; Krishnapriyan et al., 2021). One widely cited explanation is a gradient-scale imbalance: the residual loss term's gradient with respect to the network parameters can be orders of magnitude larger or smaller than the IC/BC terms' gradients, so gradient descent effectively optimizes only the dominant term for most of training. This motivates a family of adaptive loss-weighting methods, ranging from simple heuristic rescaling to fully learned per-point weights trained adversarially alongside the network."),
      p("This project asks a narrow, concrete question: on a single, well-defined stiff benchmark, how do four representative weighting strategies actually compare, under a matched architecture, optimizer, and training budget, across multiple random seeds? Rather than proposing a new method, the goal is a careful, reproducible comparison — including honest reporting of a method that underperforms expectations."),

      h1("2. Background and Related Work"),
      p("Raissi et al. (2019) introduced PINNs and demonstrated their use for forward and inverse problems across a range of PDEs using a fixed-weight sum of residual and data-fitting losses. Wang, Teng, and Perdikaris (2021) analyzed PINN training through the lens of the neural tangent kernel (NTK) and proposed rescaling loss terms according to the eigenvalues of each term's NTK, showing improved convergence on several benchmarks. McClenny and Braga-Neto (2020) proposed \"self-adaptive PINNs\" (SA-PINN), in which every collocation, IC, and BC point is assigned its own trainable weight, updated by gradient ascent on the weights simultaneously with gradient descent on the network parameters (a min-max formulation), with the intention that the network cannot ignore a hard-to-fit point without incurring an increasing penalty. Krishnapriyan et al. (2021) separately showed that for stiff PDEs, even reweighting may be insufficient, and that curriculum-style training over the PDE's own difficulty parameter is sometimes necessary. Residual-based adaptive sampling and refinement strategies (Lu et al., 2021, and related work in the DeepXDE ecosystem) address a complementary failure mode — that uniformly sampled collocation points may under-resolve regions where the residual is locally large, such as sharp interfaces."),
      p("This project draws directly on the gradient-balancing idea of Wang et al. (in a simplified, non-NTK heuristic form), the self-adaptive weighting formulation of McClenny and Braga-Neto, and residual-based adaptive resampling, combining the latter two into a single method."),

      h1("3. Problem Setup: The 1D Allen-Cahn Equation"),
      p("The Allen-Cahn equation is a reaction-diffusion PDE modelling phase separation, and is a standard stress-test for PINNs because its solution develops sharp transition layers between stable phases (u = +1 and u = -1) that are cheap to under-resolve with a smooth neural network ansatz. We use:"),
      eqBlock("u_t = eps^2 u_xx + u - u^3,      x in [-1, 1],  t in [0, 1]"),
      eqBlock("u(x, 0) = x^2 cos(pi x)"),
      eqBlock("periodic BC:  u(-1, t) = u(1, t),   u_x(-1, t) = u_x(1, t)"),
      p("with eps = 0.1. This value of eps is moderately, rather than extremely, stiff (very small eps, e.g. 1e-4, produces near-discontinuous interfaces that are even harder to resolve); it was chosen so that the ground-truth dynamics are non-trivial while keeping the finite-difference reference solution and PINN training both tractable on CPU within this project's compute budget."),
      p("The reference solution was computed with a classical method-of-lines finite-difference discretization (256 periodic grid points in x, second-order central differences for u_xx) integrated in time with an implicit stiff ODE solver (SciPy's Radau integrator, relative tolerance 1e-9), giving a numerically converged ground truth against which every PINN is scored."),
      ...figure(`${FIG}/fig2_ground_truth.png`, 430, 320, "Figure 1. Finite-difference reference solution u(x,t) for the 1D Allen-Cahn equation with eps=0.1. The two stable phases are visible as the dark bands near x=+-1, separated by a smooth transition region around x=0."),

      h1("4. Methods"),
      p("All four methods share an identical network architecture (a fully connected MLP with layers [2, 64, 64, 64, 64, 1] and tanh activations, mapping (x,t) to u), an identical Adam optimizer configuration for the network weights (learning rate 1e-3), an identical training budget (6,000 Adam steps), and identical collocation/IC/BC point counts (400 interior points, 100 initial-condition points, 100 boundary points), re-sampled once per random seed via uniform sampling. Only the loss-weighting mechanism differs between methods."),
      h2("4.1 Baseline (vanilla PINN)"),
      p("The total loss is the unweighted sum of the mean-squared PDE residual, IC residual, and BC residual (both the value-matching and derivative-matching periodic BC terms). This is the standard formulation from Raissi et al. (2019)."),
      h2("4.2 Gradient-norm balancing"),
      p("Every 200 training steps, we compute the L1 norm of the network-parameter gradient of each loss term individually (residual, IC, BC), and rescale the IC and BC weights so that their gradient magnitude is brought toward parity with the residual term's gradient magnitude, using an exponential moving average (0.9/0.1) to avoid abrupt reweighting. This is a simplified, non-NTK heuristic version of the balancing idea in Wang et al. (2021)."),
      h2("4.3 Self-adaptive weighting (SA-PINN)"),
      p("Each of the 400 residual points, 100 IC points, and 100 BC points is given its own trainable weight (parameterized as a squared value to keep it non-negative). At every training step, after the network parameters take a descent step on the weighted loss, the point-wise weights themselves take an ascent step on the same objective (i.e., a min-max / adversarial update), following McClenny and Braga-Neto (2020). The weight learning rate (1e-2) was chosen to be an order of magnitude smaller than the network's learning rate, per common practice, though we note in Section 6 that this ratio was not separately tuned and likely affects the results."),
      h2("4.4 Self-adaptive weighting + residual-based adaptive resampling (RAD)"),
      p("Identical to 4.3, but every 1,000 steps the 400 residual collocation points are resampled: 2,000 candidate points are drawn uniformly at random, the current network's residual magnitude is evaluated at each, and 400 points are resampled with replacement using the (normalized) residual magnitude as a sampling probability, concentrating future collocation points where the PDE is currently least well satisfied. Point-wise residual weights are reset after each resampling event."),

      h1("5. Experimental Setup"),
      p("Each of the four methods was trained from three random seeds (0, 1, 2), controlling network initialization and the initial collocation/IC/BC point sampling. Training loss terms were logged every 200 steps. After training, each model was evaluated on the full finite-difference reference grid (256 x points by 201 t points) using the relative L2 error, ||u_pred - u_true||_2 / ||u_true||_2, computed over the entire space-time grid. All experiments were implemented in JAX and run on CPU."),
      p("This is a deliberately reduced-scale study relative to the published literature (6,000 rather than tens of thousands of Adam steps, 3 rather than 10+ seeds, a single PDE and a single eps value) in order to fit within the compute and time budget of a course/portfolio project; Section 7 discusses what changes we would expect at larger scale."),

      h1("6. Results"),
      h2("6.1 Training loss dynamics"),
      p("Figure 2 shows the total training loss (sum of residual, IC, and BC terms, on the method's own internal weighting) over training, for seed 0. Note that because the self-adaptive methods optimize a min-max objective with growing point-wise weights, their reported total loss is not directly comparable in scale to the baseline/gradient-norm loss curves; it is shown to illustrate optimization dynamics (in particular, that the self-adaptive weights can inflate the loss even as network fit does not commensurately improve), not final accuracy."),
      ...figure(`${FIG}/fig1_loss_curves.png`, 420, 300, "Figure 2. Total training loss vs. epoch for all four methods (seed 0), log scale. The self-adaptive methods' curves reflect the growing point-wise weights and are not directly comparable in scale to the baseline/gradient-norm curves."),

      h2("6.2 Solution accuracy"),
      p("Table 1 reports the relative L2 error against the finite-difference reference, averaged over three seeds, together with the standard deviation, minimum, and maximum across seeds, and the mean wall-clock training time."),
      simpleTable(
        ["Method", "Mean rel. L2", "Std. dev.", "Min", "Max", "Mean time (s)"],
        [
          ["Baseline (equal weights)", "0.338", "0.173", "0.167", "0.576", "30.7"],
          ["Gradient-norm balancing", "0.290", "0.201", "0.115", "0.572", "37.6"],
          ["Self-adaptive (SA-PINN)", "0.437", "0.186", "0.252", "0.692", "35.1"],
          ["Self-adaptive + RAD", "0.462", "0.207", "0.268", "0.748", "35.5"],
        ]
      ),
      new Paragraph({ text: "", spacing: { after: 200 } }),
      ...figure(`${FIG}/fig4_rel_l2_comparison.png`, 400, 280, "Figure 3. Mean relative L2 error by method, error bars show one standard deviation across three seeds."),
      ...figure(`${FIG}/fig5_seed_variance.png`, 400, 280, "Figure 4. Individual per-seed relative L2 error (colored points) and the mean (black bar) for each method, illustrating substantial run-to-run variance within every method."),

      p("Two findings stand out. First, gradient-norm balancing achieves the best mean accuracy and the best single-seed result (rel. L2 = 0.115) of any method, consistent with the hypothesis that simple gradient-scale correction addresses a meaningful fraction of the vanilla PINN's difficulty on this problem. Second, and contrary to our expectation going into the project, both self-adaptive variants underperform the simpler baseline and gradient-norm methods in this configuration, with higher mean error and no improvement in seed-to-seed variance. We discuss possible reasons in Section 7."),
      p("All four methods show substantial run-to-run variance (standard deviations of 0.17-0.21 on a metric whose means range from 0.29-0.46), underscoring a point that is easy to obscure in single-run PINN papers: apparent \"convergence\" for one random seed is not a reliable indicator of a method's typical behavior, and single-seed comparisons in the wider literature should be treated with caution."),

      h2("6.3 Qualitative solution behavior"),
      p("Figure 5 shows, for seed 0, each method's predicted solution alongside the pointwise absolute error against the reference. Across all four methods, the qualitative failure mode is similar: the network reproduces the smooth long-time trend of the two stable phases reasonably well near the domain boundaries and near t=0, but under-resolves the transition region around x=0 relative to the reference, and error increases toward later times where the true solution's phase boundaries have moved. This is consistent with the well-documented tendency of PINNs to bias toward the lowest-frequency, easiest-to-fit component of a solution unless explicitly counteracted."),
      ...figure(`${FIG}/fig3_predictions_errors.png`, 430, 670, "Figure 5. Predicted solution (left) and absolute error against the finite-difference reference (right), seed 0, for each of the four methods. Seed 0 was a comparatively difficult seed for the baseline and gradient-norm methods (see Figure 4) and is shown for cross-method visual consistency, not as a best case."),

      h1("7. Discussion"),
      h2("7.1 Why might self-adaptive weighting have underperformed here?"),
      p("The result that per-point self-adaptive weighting underperformed both the vanilla baseline and gradient-norm balancing was not our prior expectation, since SA-PINN is reported to improve on vanilla PINNs in the original paper's benchmarks. Several factors plausibly contribute, none of which we were able to fully disentangle within this project's scope:"),
      bullet("Hyperparameter sensitivity: the min-max formulation introduces its own learning rate for the point-wise weights, which we set to 1e-2 following common practice but did not separately tune; too-fast weight growth can cause the network to chase a small number of hard points at the expense of global fit, especially within a comparatively short 6,000-step budget."),
      bullet("Training budget: self-adaptive weights need time to differentiate \"hard\" from \"easy\" points and for the network to respond; 6,000 steps (chosen for compute-budget reasons) may simply be too short for the min-max dynamics to settle, whereas the simpler baseline and gradient-norm methods reach a usable (if imperfect) fit faster."),
      bullet("Interaction with resampling: for the RAD variant, resetting the point-wise weights every 1,000 steps after resampling may repeatedly discard partially-converged weight information, compounding the instability rather than helping."),
      p("We view this as a genuine, if modest, negative result worth reporting rather than a bug to be explained away: it suggests that the benefit of self-adaptive weighting reported in the literature may be more sensitive to its own hyperparameters and training budget than a first read of the method suggests, and that practitioners adopting it should budget time for tuning the weight learning rate and schedule rather than treating it as a drop-in improvement."),
      h2("7.2 Limitations"),
      bullet("Single PDE, single stiffness level: all conclusions are specific to the Allen-Cahn equation at eps=0.1; results may differ at smaller eps (more stiff) or on convection-dominated or turbulent problems."),
      bullet("Compute-limited training budget: 6,000 Adam steps is modest relative to typical published PINN experiments (often 10^4-10^5 steps); some methods, particularly the self-adaptive ones, may need a longer budget to show their reported benefits."),
      bullet("Three seeds: while enough to reveal substantial variance, three seeds gives limited statistical power to distinguish methods whose means differ by less than roughly one standard deviation, as is the case here."),
      bullet("No hyperparameter search: each method used commonly-cited default settings rather than a tuned configuration; a fairer comparison would tune each method's own hyperparameters (weight learning rate, EMA decay, resampling frequency) independently."),
      h2("7.3 Future work"),
      bullet("Repeat the comparison at a smaller eps (e.g., 0.01 or 0.001) where the transition layer is sharper, to test whether the relative ranking of methods changes as the problem becomes more genuinely stiff."),
      bullet("Separately tune the self-adaptive weight learning rate and the gradient-norm EMA decay via a small grid search, to check whether the negative result in Section 6.2 is a hyperparameter artifact or a more fundamental property of the min-max formulation at short training budgets."),
      bullet("Extend the comparison to a convection-dominated benchmark (e.g., the convection equation with a high wave speed), which is reported to show different (and sometimes more extreme) PINN failure modes than the Allen-Cahn equation."),
      bullet("Increase the number of seeds (e.g., to 10) to obtain tighter confidence intervals on the mean relative L2 error for each method."),

      h1("8. Conclusion"),
      p("We implemented and compared four loss-weighting strategies for physics-informed neural networks on the stiff 1D Allen-Cahn equation: a vanilla equal-weight baseline, heuristic gradient-norm balancing, self-adaptive per-point weighting (SA-PINN), and self-adaptive weighting combined with residual-based adaptive resampling. Under a matched architecture, optimizer, and training budget across three random seeds, gradient-norm balancing gave the best mean accuracy and the best single-run result, modestly improving on the vanilla baseline, while both self-adaptive variants underperformed in this configuration. All methods showed substantial seed-to-seed variance, reinforcing that single-seed PINN results should be interpreted cautiously. We report the self-adaptive underperformance as an honest negative finding and outline the most likely explanations and the follow-up experiments needed to distinguish them."),

      h1("9. Follow-Up Study: A Stiffness Sweep, and Why It Came Back Flat"),
      p("Motivated by the apparent contradiction between our Section 6 result (self-adaptive weighting underperforming) and the original SA-PINN paper's own reported result on this same benchmark (self-adaptive weighting winning by a wide margin), we ran a follow-up experiment: a sweep of eps across five additional values spanning three further orders of magnitude (0.03, 0.01, 0.003, 0.001, 0.0001 -- the last matching the diffusion-coefficient scale used in the literature), with the baseline, gradient-norm, and self-adaptive methods each trained from three seeds at every eps, evaluated against a dedicated finite-difference reference solved at progressively finer grids to keep pace with the sharper expected interfaces."),
      h2("9.1 The result: accuracy barely depends on eps"),
      p("Figure 6 shows relative L2 error against eps for all three methods. Contrary to our expectation that smaller eps (a stiffer, more sharply-transitioning PDE) would make the problem harder and widen the gap between weighting strategies, accuracy is essentially flat from eps=0.03 down to eps=0.0001 for every method. The only point at which the methods meaningfully diverge is the original eps=0.1 configuration from Section 6."),
      ...figure(`${FIG}/fig6_stiffness_sweep.png`, 440, 300, "Figure 6. Relative L2 error vs. eps (log scale), 3 seeds per point. Accuracy is flat across three decades of stiffness for every method; eps=0.1 (rightmost region on this inverted axis) is the only configuration where methods separate."),
      h2("9.2 Why: the initial condition's own dynamics saturate, independent of eps"),
      p("We investigated this by first ruling out a numerical artifact: we re-solved the eps=0.0001 reference at double the grid resolution (3072 vs. 1536 points) and found the solution changed by well under 1%, confirming the finite-difference reference is properly converged, not under-resolving a shrinking interface."),
      p("The actual explanation is a property of the chosen initial condition. u(x,0) = x^2 cos(pi x) passes through exactly zero at x=0 and x=+-0.5, placing a broad central region of the domain very close to the PDE's unstable equilibrium (u=0 is a fixed point of the reaction term u - u^3 in isolation). That region only moves away from zero once diffusion from the neighboring, already-negative regions nudges it past the unstable point, after which the reaction term's own positive feedback takes over and drives it toward the stable equilibrium u=+1. Weaker diffusion (smaller eps) delays this nudge, but we found that the delay saturates: Figure 7 tracks the true solution at a fixed point (x=0.25, t=1) as eps shrinks, and it locks in at u is approximately 0.119 for every eps at or below approximately 0.01, within our fixed time horizon t in [0,1]. Below that threshold, the solution at t=1 simply stops changing -- so a model's accuracy against that solution necessarily stops changing too, however the model is trained."),
      ...figure(`${FIG}/fig7_saturation_mechanism.png`, 420, 280, "Figure 7. The true solution at a fixed point (x=0.25, t=1), as a function of eps. It saturates below eps~0.01, confirming the escape-from-equilibrium dynamics -- not the diffusion coefficient -- set the state we are measuring at this time horizon."),
      h2("9.3 Interpretation: a benchmark-design lesson, not a bug"),
      p("We view this as the most interesting and most defensible new finding of this project, precisely because it was not the finding we went looking for. A stiffness-parameter sweep is only informative if the ground-truth solution actually changes character as the parameter varies; for this specific initial condition and a t in [0,1] time horizon, it does not, below a modest eps threshold. This is a concrete, checkable pitfall for anyone constructing a stiffness sweep on the Allen-Cahn equation (or a similar bistable reaction-diffusion system) as a PINN benchmark: the choice of initial condition and time horizon can silently decouple the nominal stiffness parameter from the actual numerical difficulty of the regression target, producing a misleadingly flat method comparison that says more about the benchmark's construction than about the methods under test. We are not aware of this specific saturation effect being flagged in the PINN weighting-method literature, which generally treats eps as a direct proxy for difficulty without checking whether the reference solution itself remains eps-sensitive over the evaluated time horizon."),
      h2("9.4 A second likely explanation for the original discrepancy: equation normalization"),
      p("While investigating this, we also identified a more mundane but important difference between our Section 6 setup and McClenny and Braga-Neto (2020)'s original SA-PINN benchmark: their Allen-Cahn equation is specified as u_t - 0.0001 u_xx + 5u^3 - 5u = 0, i.e. a direct (unsquared) diffusion coefficient of 0.0001 together with a 5x-rescaled reaction term, whereas our Section 3 formulation uses u_t = eps^2 u_xx + u - u^3 with no reaction-term rescaling. These are not the same family of equations at matched eps: their reaction term acts five times faster, which changes the escape-from-equilibrium timescale discussed in Section 9.2 and therefore changes how much the diffusion coefficient actually matters within a fixed time horizon. A proper replication of their result would need to match this exact equation, not just the nominal diffusion coefficient; we did not complete this replication within the scope of this project and flag it as the most direct remaining next step for resolving the original discrepancy."),
      h2("9.5 Updated limitations"),
      bullet("The stiffness sweep used the same reduced 6,000-step training budget and 64-unit network as the original comparison; we cannot rule out that a crossover would appear with a larger network or longer training, independent of the saturation effect identified above."),
      bullet("The saturation effect in Section 9.2 is specific to our initial condition and the t in [0,1] horizon; a different initial condition (e.g., one without a near-zero region) or a longer time horizon would very plausibly restore eps-sensitivity and should be tested before concluding this benchmark is unsuitable in general."),
      bullet("We did not complete the equation-normalization-matched replication described in Section 9.4; the ranking disagreement with the original SA-PINN paper remains only partially explained."),

      h1("References"),
      p("Krishnapriyan, A., Gholami, A., Zhe, S., Kirby, R., and Mahoney, M. W. (2021). Characterizing possible failure modes in physics-informed neural networks. Advances in Neural Information Processing Systems, 34."),
      p("Lu, L., Meng, X., Mao, Z., and Karniadakis, G. E. (2021). DeepXDE: A deep learning library for solving differential equations. SIAM Review, 63(1), 208-228."),
      p("McClenny, L. D., and Braga-Neto, U. M. (2020). Self-adaptive physics-informed neural networks using a soft attention mechanism. arXiv preprint arXiv:2009.04544."),
      p("Raissi, M., Perdikaris, P., and Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics, 378, 686-707."),
      p("Wang, S., Teng, Y., and Perdikaris, P. (2021). Understanding and mitigating gradient pathologies in physics-informed neural networks. SIAM Journal on Scientific Computing, 43(5), A3055-A3081."),
    ],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(path.join(__dirname, "PINN_AllenCahn_Paper.docx"), buf);
  console.log("Paper written.");
});
