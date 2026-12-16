Inference
=========

A shared signal must explain both Hanford (H1) and Livingston (L1)
with consistent arrival delays and detector responses.

Pipeline
--------

1. **Prepare the strain.** Estimate each detector’s noise spectrum from
   nearby data. Use it to weight the residual between data and model.
2. **Fit two hypotheses.** Project one CCSN waveform into both detectors.
   Separately allow noise, a Blip or a local CCSN-like transient in each.
3. **Rank the event.** Average the likelihood relative to noise over each
   prior to obtain its evidence. A higher Bayesian coherence ratio (BCR)
   favours a shared source.

.. raw:: html

   <details><summary>How the coherence score is calculated</summary>
   <p>For detector <i>d</i>, combine the three relative evidences before taking logs. Noise has evidence 1.</p>
   <div class="equations">
   <i>M</i><sub>d</sub> = 0.50 + 0.25 <i>Z</i><sub>Blip,d</sub> + 0.25 <i>Z</i><sub>local,d</sub><br>
   ln BCR = ln <i>Z</i><sub>shared</sub> − ln <i>M</i><sub>H1</sub> − ln <i>M</i><sub>L1</sub>
   </div>

The :doc:`roc` use the mean log score from two repeats, integrating over
shape, amplitude and timing in 4 s of strain at 300–800 Hz.

.. raw:: html

   </details>

Posterior predictions
---------------------

We inject a rapidly rotating Richers waveform at network signal-to-noise
ratio **8**. The sky, polarization and arrival time are fixed. We use
four latent coordinates and 30–1,500 Hz with no added noise.

.. raw:: html

   <p class="legend"><span class="truth">Injection</span><span class="vae-solid">VAE median</span><span>PCA median</span></p>

.. container:: plot-pair

   .. image:: figures/ccsn_w15_5-prediction-vae.svg
      :target: _images/ccsn_w15_5-prediction-vae.svg
      :class: plot
      :alt: VAE posterior median and 90% signal interval for the rotating injection in H1 and L1. The median underestimates the peak.

   .. image:: figures/ccsn_w15_5-prediction-pca.svg
      :target: _images/ccsn_w15_5-prediction-pca.svg
      :class: plot
      :alt: PCA posterior median and 90% signal interval for the rotating injection in H1 and L1. The median underestimates the peak.

.. rst-class:: caption

   A300w15.50_SFHx · Shading shows pointwise 90% signal intervals.
   Both models underestimate the H1 peak. Two injections cannot establish
   systematic bias.

Corner plots
------------

Orange lines mark the true values of the absolute source amplitude,
absolute H1 peak and H1 power-weighted mean frequency. Contours show the 50% and 90% credible regions.

.. container:: plot-pair

   .. image:: figures/ccsn_w15_5-corners-vae.svg
      :target: _images/ccsn_w15_5-corners-vae.svg
      :class: plot
      :alt: VAE posterior for the rotating injection. Median absolute amplitude 2.34 versus injected 3.02 prior standard deviations.

   .. image:: figures/ccsn_w15_5-corners-pca.svg
      :target: _images/ccsn_w15_5-corners-pca.svg
      :class: plot
      :alt: PCA posterior for the rotating injection. Median absolute amplitude 2.00 versus injected 3.02 prior standard deviations.

.. rst-class:: caption

   Amplitude is in prior standard deviations. Each fit pools 4,096 posterior
   draws from two JAXNS runs.

.. raw:: html

   <details><summary>Nonrotating injection at the same signal-to-noise ratio</summary>

A634w0.00_SFHx was shifted 68 samples earlier and zero-padded before injection.

.. container:: plot-pair

   .. image:: figures/ccsn_w0-prediction-vae.svg
      :target: _images/ccsn_w0-prediction-vae.svg
      :class: plot
      :alt: VAE posterior median and 90% signal interval for the nonrotating injection in H1 and L1. The median underestimates the peak.

   .. image:: figures/ccsn_w0-prediction-pca.svg
      :target: _images/ccsn_w0-prediction-pca.svg
      :class: plot
      :alt: PCA posterior median and 90% signal interval for the nonrotating injection in H1 and L1. The median underestimates the peak.

.. container:: plot-pair

   .. image:: figures/ccsn_w0-corners-vae.svg
      :target: _images/ccsn_w0-corners-vae.svg
      :class: plot
      :alt: VAE posterior for the nonrotating injection. Median absolute amplitude 2.01 versus injected 2.84 prior standard deviations.

   .. image:: figures/ccsn_w0-corners-pca.svg
      :target: _images/ccsn_w0-corners-pca.svg
      :class: plot
      :alt: PCA posterior for the nonrotating injection. Median absolute amplitude 1.82 versus injected 2.84 prior standard deviations.

.. raw:: html

   </details>

.. _posterior-correlations:

Posterior latent correlations
-----------------------------

Each cell shows the correlation between two latent coordinates **within one
injection**, using posterior weights from both runs. Coordinate labels are
specific to each model.

**Rapidly rotating**

.. container:: plot-pair

   .. image:: figures/ccsn_w15_5-correlation-vae.svg
      :target: _images/ccsn_w15_5-correlation-vae.svg
      :class: plot
      :alt: VAE posterior. The strongest pair is z1 and z2, approximately −0.61.

   .. image:: figures/ccsn_w15_5-correlation-pca.svg
      :target: _images/ccsn_w15_5-correlation-pca.svg
      :class: plot
      :alt: PCA posterior. The strongest pair is z1 and z2, approximately −0.24.

**Nonrotating**

.. container:: plot-pair

   .. image:: figures/ccsn_w0-correlation-vae.svg
      :target: _images/ccsn_w0-correlation-vae.svg
      :class: plot
      :alt: VAE posterior. The strongest pair is z1 and z2, approximately −0.44.

   .. image:: figures/ccsn_w0-correlation-pca.svg
      :target: _images/ccsn_w0-correlation-pca.svg
      :class: plot
      :alt: PCA posterior. The strongest pair is z1 and z2, approximately 0.21.

The VAE shows stronger pairwise correlations in both examples. Correlation alone
cannot establish sampling efficiency.
