function outFile = generate_capture_dataset(opts)
% GENERATE_CAPTURE_DATASET  Views rendered at controlled pose offsets around
% a set of template poses, to measure the capture region of a local-view
% template: how far (along-track, lateral, heading) the robot can be from
% the pose where a template was recorded and still recognise it.
%
% Template poses are taken from an existing drive (every templateEvery-th
% pulse of its ground truth), so the drive itself provides the rest of the
% template map (distractors) for a rank test. Offsets are expressed in the
% template's body frame: dx forward, dy left, dth heading (deg). Offset
% poses closer than clearance to any reflector are skipped (flagged).
%
% Sweeps per template: dx, dy and dth 1D sweeps (others zero), plus the
% dx-dth and dy-dth planes.
arguments
    opts struct = struct()
end
here = fileparts(mfilename('fullpath'));
projectRoot = fileparts(here);
o = struct( ...
    'simRoot',        fullfile(projectRoot, 'sim', 'simulator'), ...   % local copy, see sim/simulator/README.md
    'species',        'HRTF_Phyllostomus_Discolor_azel', ...   % axis-corrected HRTF
    'drive',          fullfile(fileparts(fileparts(mfilename('fullpath'))), 'data', 'indoor_r3.mat'), ...
    'scene',          'indoor', ...
    'templateEvery',  400, ...
    'maxRange',       10.0, ...
    'noiseAmplitude', 1.5e-6, ...
    'callDuration',   0.003, ...
    'clearance',      0.15, ...
    'seed',           21, ...
    'outFile',        fullfile(fileparts(fileparts(mfilename('fullpath'))), 'data', 'capture_indoor.mat'));
fn = fieldnames(opts);
for k = 1:numel(fn); o.(fn{k}) = opts.(fn{k}); end
addpath(fullfile(o.simRoot, 'src'));
addpath(here);

hrtf = HRTFModel(fullfile(o.simRoot, 'Data', [o.species '.mat']));
renderer = SonarRenderer('MaxRange', o.maxRange, 'NoiseAmplitude', o.noiseAmplitude, ...
    'CallDuration', o.callDuration);
switch o.scene
    case 'indoor'; env = buildIndoorScene(hrtf.FreqVec(1), hrtf.FreqVec(end), 11, 1.5);
    case 'city';   env = buildCityScene(hrtf.FreqVec(1), hrtf.FreqVec(end), 11, 1);
end
drive = load(o.drive, 'gt_pose');
tIdx = (o.templateEvery : o.templateEvery : size(drive.gt_pose, 1) - 1)';
tPose = drive.gt_pose(tIdx, :);

% offset lists [dx dy dth(deg) sweepId]; sweep ids: 1 dx, 2 dy, 3 dth, 4 dx-dth, 5 dy-dth
dx = (-2.0 : 0.1 : 2.0)'; dy = (-0.6 : 0.05 : 0.6)'; dth = (-90 : 5 : 90)';
off = [dx, 0*dx, 0*dx, 1 + 0*dx; 0*dy, dy, 0*dy, 2 + 0*dy; 0*dth, 0*dth, dth, 3 + 0*dth];
[A, B] = meshgrid(-1.5 : 0.25 : 1.5, -60 : 10 : 60); off = [off; A(:), 0*A(:), B(:), 4 + 0*A(:)];
[A, B] = meshgrid(-0.5 : 0.1 : 0.5, -60 : 10 : 60); off = [off; 0*A(:), A(:), B(:), 5 + 0*A(:)];
nOff = size(off, 1); nT = size(tPose, 1);
fprintf('capture dataset: %d templates x %d offsets = %d views\n', nT, nOff, nT * nOff);

% absolute query poses
Q = zeros(nT * nOff, 3); meta = zeros(nT * nOff, 6);   % [templateIdx offIdx dx dy dth sweep]
k = 0;
for t = 1:nT
    p = tPose(t, :); c = cos(p(3)); s = sin(p(3));
    for j = 1:nOff
        k = k + 1;
        Q(k, :) = [p(1) + c*off(j,1) - s*off(j,2), p(2) + s*off(j,1) + c*off(j,2), p(3) + deg2rad(off(j,3))];
        meta(k, :) = [t, j, off(j, :)];
    end
end
% clearance flags
valid = true(size(Q, 1), 1);
for k = 1:size(Q, 1)
    pq = [Q(k, 1:2), 0.05];
    near = find(vecnorm(env.Positions(:, 1:2) - pq(1:2), 2, 2) < 2.5)';
    for j = near
        q = env.nearestPoint(j, pq);
        if ~any(isnan(q)) && norm(q(1:2) - pq(1:2)) < o.clearance; valid(k) = false; break; end
    end
end
fprintf('  %d of %d offset poses collide with the scene (flagged, rendered anyway)\n', sum(~valid), numel(valid));

[callWave, Fs] = renderer.synthesizeCall(hrtf);
Nfft = 2^nextpow2(2 * numel(callWave));
L = ceil((2 * o.maxRange + 0.01) / renderer.SpeedOfSound * Fs) + Nfft + 1;
N = size(Q, 1);
echoL = zeros(N, L, 'int16'); echoR = zeros(N, L, 'int16'); scale = zeros(N, 1);
seeds = o.seed * 100000 + (1:N);
tic;
parfor k = 1:N
    [l, r, sc] = renderOne(Q(k, :), env, hrtf, renderer, L, seeds(k));
    echoL(k, :) = l; echoR(k, :) = r; scale(k) = sc;
end
fprintf('  rendered in %.1f s\n', toc);

data = struct();
data.query_pose = Q; data.offsets = meta; data.valid = valid;
data.template_pose = tPose; data.template_index = tIdx;
data.echo_left = echoL; data.echo_right = echoR; data.echo_scale = scale;
m = struct(); m.fs = Fs; m.speed_of_sound = renderer.SpeedOfSound; m.max_range = o.maxRange;
m.call = callWave(:)'; m.noise_amplitude = o.noiseAmplitude; m.drive = o.drive; m.scene = o.scene;
data.meta = m;
save(o.outFile, '-struct', 'data', '-v7');
info = dir(o.outFile);
fprintf('  wrote %s (%.1f MB)\n', o.outFile, info.bytes / 1e6);
outFile = o.outFile;
end

function [l, r, s] = renderOne(p, env, hrtf, renderer, L, seed)
rng(seed);
robot = BatRobot();
robot.X = p(1); robot.Y = p(2); robot.Theta = rad2deg(p(3));
[sigL, sigR] = renderer.renderEcho(robot, env, hrtf);
sigL = fitLen(sigL, L, renderer.NoiseAmplitude); sigR = fitLen(sigR, L, renderer.NoiseAmplitude);
s = max([abs(sigL); abs(sigR); eps]) / 32767;
l = int16(round(sigL' / s)); r = int16(round(sigR' / s));
end

function x = fitLen(x, L, a)
if numel(x) >= L; x = x(1:L); else; x = [x; a * randn(L - numel(x), 1)]; end
end
