%% SECTION_2_FIXED_DATASET_SPLIT.m
% Fixed train/validation/test split for Reviewer Comment II
% Automatically searches for real_stage1_data.mat

clear;
clc;
close all;

fprintf('\n============================================\n');
fprintf('   FIXED STEGANALYSIS DATASET SPLIT\n');
fprintf('============================================\n\n');

%% ------------------------------------------------------------------------
% Locate real_stage1_data.mat automatically
%% ------------------------------------------------------------------------

currentFolder = fileparts(mfilename('fullpath'));

fprintf('Current folder:\n%s\n\n', currentFolder);

fileInfo = dir(fullfile(currentFolder,'**','real_stage1_data.mat'));

if isempty(fileInfo)
    error(['Cannot find real_stage1_data.mat.', newline,...
           'Place this script inside your project folder.']);
end

dataFile = fullfile(fileInfo(1).folder,fileInfo(1).name);

fprintf('Dataset found:\n%s\n\n',dataFile);

%% ------------------------------------------------------------------------
% Load data
%% ------------------------------------------------------------------------

S = load(dataFile);

fprintf('Variables inside MAT file:\n');
disp(fieldnames(S));

%% ------------------------------------------------------------------------
% Automatically determine image variables
%% ------------------------------------------------------------------------

vars = fieldnames(S);

imgNames = {};

for k = 1:length(vars)

    A = S.(vars{k});

    if isnumeric(A)

        if ndims(A)>=3

            imgNames{end+1}=vars{k};

        end

    end

end

fprintf('\nImage variables detected:\n');
disp(imgNames);

if length(imgNames)<2

    error('Unable to identify cover and stego image variables.');

end

coverImages = S.(imgNames{1});
stegoImages = S.(imgNames{2});

%% ------------------------------------------------------------------------
% Number of image pairs
%% ------------------------------------------------------------------------

N = size(coverImages,ndims(coverImages));

fprintf('\nTotal image pairs : %d\n',N);

%% ------------------------------------------------------------------------
% Fixed random split
%% ------------------------------------------------------------------------

rng(42);

idx = randperm(N);

nTrain = round(0.70*N);
nVal   = round(0.15*N);
nTest  = N-nTrain-nVal;

trainIdx = idx(1:nTrain);

valIdx = idx(nTrain+1:nTrain+nVal);

testIdx = idx(nTrain+nVal+1:end);

fprintf('\n');
fprintf('Training   : %d\n',length(trainIdx));
fprintf('Validation : %d\n',length(valIdx));
fprintf('Testing    : %d\n',length(testIdx));

%% ------------------------------------------------------------------------
% Leakage check
%% ------------------------------------------------------------------------

assert(isempty(intersect(trainIdx,valIdx)));
assert(isempty(intersect(trainIdx,testIdx)));
assert(isempty(intersect(valIdx,testIdx)));

fprintf('\nNo overlap detected.\n');

%% ------------------------------------------------------------------------
% Save split
%% ------------------------------------------------------------------------

save(fullfile(currentFolder,'steganalysis_fixed_split.mat'),...
    'trainIdx',...
    'valIdx',...
    'testIdx',...
    'nTrain',...
    'nVal',...
    'nTest',...
    'N');

fprintf('\n');
fprintf('Saved:\n');
fprintf('%s\n',fullfile(currentFolder,'steganalysis_fixed_split.mat'));

fprintf('\nDONE.\n');