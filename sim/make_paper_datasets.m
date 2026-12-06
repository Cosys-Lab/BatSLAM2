% MAKE_PAPER_DATASETS  Render all simulated datasets used in the paper into
% ../data/ (17 files, about 15 GB in total). Run from this folder:
%
%   matlab -batch "make_paper_datasets"
%
% The experiment files in ../experiments/ refer to these file names.

here = fileparts(mfilename('fullpath'));
D = fullfile(fileparts(here), 'data');

% worlds and drives
generate_dataset(struct('outFile', fullfile(D, 'hall.mat')));
generate_dataset(struct('scene', 'indoor', 'routeSeed', 3, 'routeLength', 1000, 'outFile', fullfile(D, 'indoor_r3.mat')));
generate_dataset(struct('scene', 'indoor', 'routeSeed', 5, 'routeLength', 1000, 'seed', 5, 'outFile', fullfile(D, 'indoor_r5.mat')));
generate_dataset(struct('scene', 'indoor', 'routeSeed', 7, 'routeLength', 1000, 'seed', 7, 'outFile', fullfile(D, 'indoor_r7.mat')));
generate_dataset(struct('scene', 'city', 'sceneVariety', 1, 'routeSeed', 3, 'routeLength', 1000, 'outFile', fullfile(D, 'city.mat')));

% degraded sensors (drive of indoor_r3)
generate_dataset(struct('scene', 'indoor', 'routeSeed', 3, 'routeLength', 1000, 'noiseAmplitude', 5e-6, ...
    'outFile', fullfile(D, 'indoor_r3_noise5e-6.mat')));
generate_dataset(struct('scene', 'indoor', 'routeSeed', 3, 'routeLength', 1000, 'noiseAmplitude', 1.5e-5, ...
    'outFile', fullfile(D, 'indoor_r3_noise1.5e-5.mat')));
generate_dataset(struct('scene', 'indoor', 'routeSeed', 3, 'routeLength', 1000, 'noiseAmplitude', 1.5e-5, 'maxRange', 5, ...
    'outFile', fullfile(D, 'indoor_r3_oldsensor.mat')));

% sensor study (city, 0.45 m pulse spacing): 5 m or 10 m range, noise 1.5e-5 or 1.5e-6
b = struct('scene', 'city', 'sceneVariety', 1, 'routeSeed', 3, 'routeLength', 1000, 'ds', 0.45);
v = {'snr_A_base', 5, 1.5e-5; 'snr_B_range10', 10, 1.5e-5; 'snr_C_snr20dB', 5, 1.5e-6; 'snr_D_both', 10, 1.5e-6};
for k = 1:size(v, 1)
    o = b; o.maxRange = v{k, 2}; o.noiseAmplitude = v{k, 3}; o.outFile = fullfile(D, [v{k, 1} '.mat']);
    generate_dataset(o);
end

% capture region of the templates along the indoor_r3 drive
generate_capture_dataset(struct('drive', fullfile(D, 'indoor_r3.mat'), 'outFile', fullfile(D, 'capture_indoor.mat')));

% long drive and pulse rate (added in v1.1, IEEE Access revision)
generate_dataset(struct('scene', 'indoor', 'routeSeed', 22, 'routeLength', 5500, 'seed', 22, ...
    'outFile', fullfile(D, 'indoor_5km.mat')));
generate_dataset(struct('scene', 'indoor', 'routeSeed', 3, 'routeLength', 1000, 'ds', 0.075, ...
    'outFile', fullfile(D, 'indoor_r3_20hz.mat')));
