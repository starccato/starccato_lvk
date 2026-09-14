"""Check prepared inputs independently of the sampler, without modifying them."""
import json
from pathlib import Path
import numpy as np
import h5py
from evidence_comparison_models import sha
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data,whitened_band_power

rows=[]
for root in [Path('out_frozen_coherence'),Path('out_frozen_paired_coherence')]:
    for path in sorted(root.glob('data/*/manifest.json')):
        m=json.loads(path.read_text());bundles=m['bundles'];h={}
        for filename,digest in m['bundle_sha256'].items():assert sha(filename)==digest
        epochs=[]
        for d in ['H1','L1']:
            with h5py.File(bundles['noise'][d]) as n,h5py.File(bundles['inj_ccsn'][d]) as inj:
                for key in ['psd/values','psd/frequencies']:np.testing.assert_array_equal(n[key][:],inj[key][:])
                assert dict(n['strain'].attrs)==dict(inj['strain'].attrs)
                h[d]=inj['strain/values'][:]-n['strain/values'][:]
                assert np.isfinite(h[d]).all()
                epochs.append(float(n['strain'].attrs['t0']))
        prep=prepare_multi_detector_data(['H1','L1'],bundle_paths=bundles['noise'],flow=300,fmax=800)
        frequency=np.fft.rfftfreq(len(h['H1']),1/4096);df=frequency[1]-frequency[0]
        antenna={};aligned={};measured={}
        for d in prep.detectors:
            delay=float(d.delay_from_geocenter(m['sky']['ra'],m['sky']['dec'],prep.gmst))
            f=float(d.antenna_pattern(m['sky']['ra'],m['sky']['dec'],m['sky']['psi'],prep.gmst)['p'])
            antenna[d.name]=f
            hd=np.fft.rfft(h[d.name])/4096
            # Epochs must coincide, so a common geocentric time/FFT origin
            # cancels when comparing deprojected strains between detectors.
            aligned[d.name]=hd*np.exp(2j*np.pi*frequency*delay)/f
            band_data=prep.detector_data[d.name]
            psd=np.asarray(band_data.psd_likelihood)
            inv=np.where(np.asarray(band_data.band_mask)&np.isfinite(psd)&(psd>0),1/psd,0)
            measured[d.name]=float(np.sqrt(4*df*np.sum(abs(hd)**2*inv)))
        assert abs(epochs[0]-epochs[1])<1e-9
        band=(frequency>=300)&(frequency<=800)
        relative=float(np.linalg.norm((aligned['H1']-aligned['L1'])[band])/np.linalg.norm(aligned['H1'][band]))
        assert relative<1e-7,(path,relative)
        snr=np.hypot(*measured.values())
        assert abs(snr-m['snr']['inj_ccsn'])<1e-5,(path,snr,m['snr'])
        real=prepare_multi_detector_data(['H1','L1'],bundle_paths=bundles['real_glitch'],flow=300,fmax=800)
        host=real.detector_data[m['glitch_det']]
        hp=np.asarray(host.psd_likelihood)
        weight=np.zeros_like(hp)
        good=np.asarray(host.band_mask)&np.isfinite(hp)&(hp>0)
        weight[good]=1/np.sqrt(hp[good])
        white=np.fft.irfft(np.fft.rfft(host.windowed_strain)*weight,n=len(host.time))
        near=np.flatnonzero(abs(host.time)<=.25)
        peak=near[np.argmax(abs(white[near]))]
        timing={'host_band_peak_offset_ms':float(host.time[peak]*1000),
                'peak_within_10ms':bool(abs(host.time[peak])<=.01),
                'scope':'observed 300-800 Hz peak within +/-250ms; annotation only, not a waveform-centre estimate or selection cut'}
        rows.append({'cohort':root.name,'event':path.parent.name,'manifest_sha256':sha(path),
                     'injected_snr':measured,'network_snr':float(snr),'antenna_plus':antenna,
                     'cross_detector_deprojected_relative_error':relative,
                     'noise_psd_checks':{d:whitened_band_power(v) for d,v in prep.detector_data.items()},
                     'real_glitch_timing_annotation':timing,
                     'unchanged_injection_psds':True,'all_bundle_hashes_match':True})
Path('out_frozen_paired_coherence/input_validation.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
