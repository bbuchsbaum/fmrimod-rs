# Independent acquisition and measurement rules

The [sample](results/sample.json) was selected using the [original
order and availability rule](PLAN.md) with [fetch.py](fetch.py). Among
the first 50 subjects in that order, 18 lacked one or more files and
32 had all six. TR from the echo-2 JSONs is 3 seconds. Both peripheral
channels are present in the first-session metadata, sampled at 40 or
50 Hz. No waveforms, images or endpoint results were used to choose
the sample or the following rules.

## Peripheral recording

From the released channel labels and sampling rates, compute the median
Welch spectrum on 80 s Hann windows with 50% overlap and constant
detrending. Use the largest bin from 0.12 to 0.45 Hz for respiration
and from 0.65 to 1.80 Hz for pulse. Reject a peak if less than three
times that band's median spectral power, or if constant, under 160 s
or missing over 5% of samples. Linearly interpolate isolated missing
samples before spectral estimation. Use only first-session valid
estimates for a frequency-informed model. In their absence fall back
to .30 Hz for respiration or 1.00 Hz for pulse and retain flags.
Session 2 estimates assess transfer only. Report paired absolute changes
in Hz and after aliasing to the acquisition band, with availability.
These waveforms may have harmonics or recording artifacts. A peak may
be different from the dominant frequency in BOLD.

## Images

Use session 2 echo 2 at the original spatial resolution. Apply AFNI
3dvolreg with a fixed fifth-volume reference and cubic interpolation.
Use the intersection of a brain mask from 3dAutomask on the registered
run with the image field. Uniformly sample 256 distinct intracranial
locations without looking at task fits, PCG64 seeds [4620020, index].
Use relative percent change about the retained mean. Mark nonfinite
and effectively zero means or residuals unavailable. Discard the first
four volumes, nonfinite motion and framewise displacement above 0.5 mm.
Sum absolute differences in three translations plus a 50 mm radius
times the three absolute rotation differences in radians. No temporal
interpolation or closing gaps. Include an intercept, cosine drift
through 128 seconds and six motion regressors. Require full design rank
and 30 residual df. Report exclusions and all subject-level counts.

Use the earlier synthetic block and randomized event-pair predictors
from [external.py](../ordinary-inference/external.py), with fresh
PCG64 [4620021, subject index, task index] seeds and the same common
event nuisance, preserving original onsets through censoring. Compare
at exactly the same locations, adding 0.5 times each predictor in a
paired refit. Measure pseudo-task rejections, full widths, change in
rejection with signal and equivariance. Report equal-weight means
over participants with 95% percentile limits using 10,000 paired
subject resamples and seed 4620022. Repeat the original synthetic
assignment test only for the randomized predictor. Freeze the methods
and their calibration draws before fitting the scans. No tuning or
excluding people based on these results.

This checks sensitivity to real noise. It cannot identify absolute task
coverage. Motion correction, data-dependent masks and motion covariates
are practical choices outside the fixed Gaussian model. The separate
echo and native-space pipeline are deliberate. There is no claim of
multi-echo denoising, population prevalence or spatial multiplicity
control. Record public object, provider and sampled-array hashes.
Do not commit the images or waveform arrays.
