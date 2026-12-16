:hide-toc:

STARCCATO-LVK
=============

Can one core-collapse supernova explain the strain in both LIGO detectors,
or is the burst a local glitch?

.. image:: figures/network.svg
   :target: _images/network.svg
   :class: plot
   :alt: A simulated supernova produces related signals at Hanford and Livingston. A Blip injected at Hanford leaves Livingston quiet.

.. rst-class:: caption

   Injected strain at Hanford (H1) and Livingston (L1) with no added noise.

.. toctree::
   :hidden:
   :maxdepth: 2

   ccsn
   inference
   roc

* :doc:`ccsn` — Compare training waveforms, prior draws and reconstruction errors.
* :doc:`inference` — Check the recovered strain against known injections.
* :doc:`roc` — See how often injections outrank Blips and background.

`Run the example notebook <https://github.com/starccato/starccato_lvk/blob/main/examples/burst_evidence_demo.ipynb>`_
