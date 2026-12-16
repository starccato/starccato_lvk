ROC curves
==========

How often does a CCSN injection score higher than a Blip or an off-trigger
background segment? Lowering the :doc:`coherence threshold <inference>`
accepts more of both.

.. raw:: html

   <p class="legend"><span>PCA · 8 components</span><span class="vae">VAE · 5 dimensions</span><span class="chance">Chance</span></p>
   <div class="roc-pair"><div><p>CCSN vs Blips</p>

.. image:: figures/roc-blips.svg
   :target: _images/roc-blips.svg
   :class: plot
   :alt: The ROC curves almost coincide. Area under the curve is 0.960 for PCA and 0.954 for VAE.

.. raw:: html

   </div><div><p>CCSN vs background</p>

.. image:: figures/roc-background.svg
   :target: _images/roc-background.svg
   :class: plot
   :alt: Both ROC curves rise less steeply against background. Area under the curve is 0.871 for PCA and 0.890 for VAE.

.. raw:: html

   </div></div>

Area under the curve
--------------------

.. list-table::
   :header-rows: 1

   * - Comparison
     - PCA
     - VAE
   * - Blips
     - 0.960 [0.933, 0.981]
     - 0.954 [0.926, 0.977]
   * - Background
     - 0.871 [0.809, 0.927]
     - 0.890 [0.833, 0.940]

Both models separate injections from Blips more reliably than from background.
The paired 95% intervals for the PCA–VAE difference include zero in both comparisons.

.. raw:: html

   <details><summary>Sample and uncertainty</summary>

* **95 of 100 groups** had usable data. Each contained an O3b Blip,
  off-trigger strain and a Richers injection in that strain (285 cases).
* **Network SNR** was 4, 6, 8, 12 or 16. Detector pairings were synthetic
  and sky positions known. Both models used denoised O3a Blip priors.
* **95% intervals** use 20,000 paired bootstrap resamples of groups.
  PCA minus VAE spans [−0.003, 0.017] for Blips and [−0.048, 0.002] for background.

.. raw:: html

   </details>

One false positive changes the rate by 1/95. This sample cannot resolve rare false alarms.
