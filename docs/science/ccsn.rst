Waveform priors
===============

A variational autoencoder (VAE) decodes Gaussian draws into waveforms.
Principal component analysis (PCA) combines learned shapes with Gaussian weights.

CCSN prior
----------

The `Richers catalogue <https://zenodo.org/records/201145>`_ models rotating
core-collapse supernovae (CCSNe). We used **1,065** waveforms for training and **194** for validation.

.. image:: figures/ccsn-draws.svg
   :target: _images/ccsn-draws.svg
   :class: plot
   :alt: Three training simulations and three independent draws each from the four-dimensional VAE and PCA priors.

.. rst-class:: caption

   Independent prior draws at latent size 4. Each trace is scaled to its own peak.

Reconstruction and latent correlations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The VAE has lower error at sizes 4 and 8. PCA coordinates are less correlated
across validation waveforms at every size.

.. container:: plot-pair

   .. image:: figures/ccsn-mse.svg
      :target: _images/ccsn-mse.svg
      :class: plot
      :alt: CCSN median MSE is lower for the VAE at sizes 4 and 8 and PCA at sizes 16 and 32.

   .. image:: figures/ccsn-latent.svg
      :target: _images/ccsn-latent.svg
      :class: plot
      :alt: Mean absolute correlation between latent coordinates at size 32 is 0.22 for VAE and 0.10 for PCA.

.. rst-class:: caption

   :download:`Summary (CSV) <figures/ccsn.csv>` · :download:`All latent pairs (CSV) <figures/ccsn-pairs.csv>` · :ref:`Plot guide <metrics>`

.. raw:: html

   <details><summary>Latent correlation matrices · size 4, VAE seed 0</summary>

.. container:: plot-pair

   .. image:: figures/ccsn-correlation-vae.svg
      :target: _images/ccsn-correlation-vae.svg
      :class: plot
      :alt: VAE validation codes. The strongest pair is z1 and z4 at 0.22.

   .. image:: figures/ccsn-correlation-pca.svg
      :target: _images/ccsn-correlation-pca.svg
      :class: plot
      :alt: PCA validation scores. The strongest pair is z1 and z3 at 0.13.

.. raw:: html

   </details>

.. _glitch:

Glitch prior
------------

`Gravity Spy <https://zenodo.org/records/5649212>`_ lists **500,524 triggers**
across H1 and L1 in O3a and O3b. **15,433** carry the Blip label.

.. raw:: html

   <details><summary>Counts by detector and run</summary>

.. list-table::
   :header-rows: 1

   * - Run
     - H1 triggers
     - L1 triggers
     - H1 Blips
     - L1 Blips
   * - O3a
     - 80,763
     - 127,500
     - 5,094
     - 2,895
   * - O3b
     - 99,568
     - 192,693
     - 4,123
     - 3,321

.. rst-class:: caption

   Counts include repeated triggers and 26,341 rows labelled No Glitch.
   Excluding those rows leaves 474,183 classifications.

.. raw:: html

   </details>

We select Blips with Gravity Spy confidence ≥ 0.90 and duration ≥ 125 ms.
We train on **1,000 O3 Blips** and validate on **150 O3a Blips** (SNR ≥ 25).

We whiten the strain at 300–800 Hz and take 125 ms around each peak.
Both models use these samples directly. Adding both polarities after the
split gives 2,000 training and 300 validation waveforms.

.. image:: figures/blip-draws.svg
   :target: _images/blip-draws.svg
   :class: plot
   :alt: Three peak-aligned O3 training Blips beside independent four-dimensional VAE and PCA prior draws.

.. rst-class:: caption

   Independent prior draws at latent size 4. Each trace is scaled to its own peak.

Reconstruction and latent correlations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The VAE has lower mean error at sizes 2 and 3. PCA has lower error from
size 4 onward. At size 32, mean absolute latent correlation is **0.38**
for the VAE and **0.085** for PCA.

.. container:: plot-pair

   .. image:: figures/blip-mse.svg
      :target: _images/blip-mse.svg
      :class: plot
      :alt: PCA mean MSE falls from 0.173 to 0.106. VAE mean MSE is lowest at size 12, at 0.143.

   .. image:: figures/blip-latent.svg
      :target: _images/blip-latent.svg
      :class: plot
      :alt: Mean absolute correlation between Blip latents at size 32 is 0.38 for the VAE and 0.085 for PCA.

.. rst-class:: caption

   :download:`Summary (CSV) <figures/blip.csv>` · :download:`All latent pairs (CSV) <figures/blip-pairs.csv>` · `Study report <https://github.com/starccato/starccato_lvk/blob/main/studies/blip_shapes/direct_20261216_r1/REPORT.md>`_

.. raw:: html

   <details><summary>Latent correlation matrices · size 4, VAE seed 0</summary>

.. container:: plot-pair

   .. image:: figures/blip-correlation-vae.svg
      :target: _images/blip-correlation-vae.svg
      :class: plot
      :alt: Blip VAE validation codes. The strongest pair is z1 and z3 at −0.66.

   .. image:: figures/blip-correlation-pca.svg
      :target: _images/blip-correlation-pca.svg
      :class: plot
      :alt: Blip PCA validation scores. The strongest pair is z1 and z3 at −0.47.

.. raw:: html

   </details>

.. _metrics:

Reading the plots
-----------------

* **MSE** measures reconstruction error on standardized validation waveforms.
  We take the median over CCSNe. For Blips, we apply each event’s frequency
  mask to the reconstruction, then average errors over signs and events.
* **Latent correlation** averages the absolute Pearson correlation over
  distinct pairs of VAE encoder means or PCA coefficients across validation events. Each Blip
  contributes once, with its peak aligned to positive polarity.
* **VAE markers** show the median for CCSNe and mean for Blips. Bars span
  three training seeds. The Blip validation set also guides checkpoint selection.

The priors draw independent Gaussian coordinates. See
:ref:`posterior correlations <posterior-correlations>` for individual injections.
