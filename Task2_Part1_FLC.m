%% =========================================================
%  STW7085CEM — Advanced Machine Learning
%  Task 2 | Part 1 — Mamdani Fuzzy Logic Controller
%  Smart Home Assistive Environment
%
%  Requirements: MATLAB Fuzzy Logic Toolbox
%  Run sections sequentially with Ctrl+Enter, or run all.
%% =========================================================

clear; clc; close all;

%% ---------------------------------------------------------
%  SECTION 1 — Build the Mamdani FIS
%% ---------------------------------------------------------

fis = mamfis('Name', 'SmartHomeFLC');

% ---- INPUT 1: Temperature (°C, 0–40) ----------------
fis = addInput(fis, [0 40], 'Name', 'Temperature');
fis = addMF(fis, 'Temperature', 'trapmf', [0  0  0  15],  'Name', 'cold');
fis = addMF(fis, 'Temperature', 'trimf',  [10 18 22],     'Name', 'cool');
fis = addMF(fis, 'Temperature', 'trimf',  [20 22 25],     'Name', 'comfort');
fis = addMF(fis, 'Temperature', 'trimf',  [23 28 32],     'Name', 'warm');
fis = addMF(fis, 'Temperature', 'trapmf', [30 40 40 40],  'Name', 'hot');

% ---- INPUT 2: Humidity (%, 0–100) -------------------
fis = addInput(fis, [0 100], 'Name', 'Humidity');
fis = addMF(fis, 'Humidity', 'trapmf', [0  0  0  30],   'Name', 'dry');
fis = addMF(fis, 'Humidity', 'trimf',  [25 45 65],      'Name', 'normal');
fis = addMF(fis, 'Humidity', 'trapmf', [60 100 100 100],'Name', 'humid');

% ---- INPUT 3: LightLevel (lux, 0–1000) --------------
fis = addInput(fis, [0 1000], 'Name', 'LightLevel');
fis = addMF(fis, 'LightLevel', 'trapmf', [0  0   0  200],      'Name', 'dark');
fis = addMF(fis, 'LightLevel', 'trimf',  [100 300 500],        'Name', 'dim');
fis = addMF(fis, 'LightLevel', 'trapmf', [300 600 1000 1000],  'Name', 'bright');

% ---- INPUT 4: TimeOfDay (hour, 0–24) ----------------
fis = addInput(fis, [0 24], 'Name', 'TimeOfDay');
fis = addMF(fis, 'TimeOfDay', 'trapmf', [0  0  6  8],  'Name', 'night');
fis = addMF(fis, 'TimeOfDay', 'trimf',  [6  9  12],    'Name', 'morning');
fis = addMF(fis, 'TimeOfDay', 'trimf',  [11 14 17],    'Name', 'afternoon');
fis = addMF(fis, 'TimeOfDay', 'trapmf', [16 18 22 24], 'Name', 'evening');

% ---- INPUT 5: UserActivity (%, 0–100) ---------------
fis = addInput(fis, [0 100], 'Name', 'UserActivity');
fis = addMF(fis, 'UserActivity', 'trimf', [0   0  30],  'Name', 'inactive');
fis = addMF(fis, 'UserActivity', 'trimf', [20 50  80],  'Name', 'moderate');
fis = addMF(fis, 'UserActivity', 'trimf', [70 100 100], 'Name', 'active');

% ---- OUTPUT 1: HeaterPower (%, 0–100) ---------------
fis = addOutput(fis, [0 100], 'Name', 'HeaterPower');
fis = addMF(fis, 'HeaterPower', 'trimf', [0   0  20],  'Name', 'off');
fis = addMF(fis, 'HeaterPower', 'trimf', [10 30  50],  'Name', 'low');
fis = addMF(fis, 'HeaterPower', 'trimf', [40 60  75],  'Name', 'medium');
fis = addMF(fis, 'HeaterPower', 'trimf', [65 100 100], 'Name', 'high');

% ---- OUTPUT 2: FanSpeed (%, 0–100) ------------------
fis = addOutput(fis, [0 100], 'Name', 'FanSpeed');
fis = addMF(fis, 'FanSpeed', 'trimf', [0   0  15],  'Name', 'off');
fis = addMF(fis, 'FanSpeed', 'trimf', [10 30  50],  'Name', 'low');
fis = addMF(fis, 'FanSpeed', 'trimf', [40 60  75],  'Name', 'medium');
fis = addMF(fis, 'FanSpeed', 'trimf', [65 100 100], 'Name', 'high');

% ---- OUTPUT 3: BlindPosition (%, 0–100) -------------
fis = addOutput(fis, [0 100], 'Name', 'BlindPosition');
fis = addMF(fis, 'BlindPosition', 'trimf', [0   0  20],  'Name', 'closed');
fis = addMF(fis, 'BlindPosition', 'trimf', [30 50  70],  'Name', 'half');
fis = addMF(fis, 'BlindPosition', 'trimf', [60 100 100], 'Name', 'open');

% ---- OUTPUT 4: LightDimmer (%, 0–100) ---------------
fis = addOutput(fis, [0 100], 'Name', 'LightDimmer');
fis = addMF(fis, 'LightDimmer', 'trimf', [0   0  10],  'Name', 'off');
fis = addMF(fis, 'LightDimmer', 'trimf', [5  25  45],  'Name', 'low');
fis = addMF(fis, 'LightDimmer', 'trimf', [35 55  75],  'Name', 'medium');
fis = addMF(fis, 'LightDimmer', 'trimf', [65 100 100], 'Name', 'high');

disp('FIS inputs and membership functions defined.');

%% ---------------------------------------------------------
%  SECTION 2 — Define the 25-Rule Base
%
%  Rule matrix columns:
%  [Temp  Hum  Light  ToD  Act | Heater  Fan  Blind  Dimmer | weight  conn]
%  conn: 1=AND, 2=OR   |  0 = "don't care" antecedent
%% ---------------------------------------------------------

ruleList = [
    %  Temp  Hum  Light  ToD  Act    Heat  Fan  Blind  Dim   W  C
    % --- Thermal management ---
    1    0    0    0    0      4    0    0    0     1  1  ;  % cold  → heater HIGH
    2    0    0    0    0      3    0    0    0     1  1  ;  % cool  → heater MEDIUM
    3    0    0    0    0      1    0    0    0     1  1  ;  % comfort → heater OFF
    4    0    0    0    0      0    3    0    0     1  1  ;  % warm  → fan MEDIUM
    5    0    0    0    0      0    4    0    0     1  1  ;  % hot   → fan HIGH
    5    0    0    0    0      1    0    0    0     1  1  ;  % hot   → heater OFF
    1    0    0    0    0      0    1    0    0     1  1  ;  % cold  → fan OFF
    % --- Humidity adjustments ---
    5    3    0    0    0      0    4    0    0     1  1  ;  % hot & humid → fan HIGH
    1    1    0    0    0      4    0    0    0     1  1  ;  % cold & dry  → heater HIGH
    0    2    0    0    0      0    2    0    0     1  1  ;  % normal hum  → fan LOW
    % --- Blind control ---
    0    0    3    3    0      0    0    1    0     1  1  ;  % bright & afternoon → blind CLOSED
    0    0    2    2    0      0    0    2    0     1  1  ;  % dim & morning     → blind HALF
    0    0    1    1    0      0    0    1    0     1  1  ;  % dark & night      → blind CLOSED
    0    0    3    2    0      0    0    3    0     1  1  ;  % bright & morning  → blind OPEN
    % --- Artificial lighting ---
    0    0    1    1    0      0    0    0    2     1  1  ;  % night & dark  → dimmer LOW
    0    0    0    4    1      0    0    0    3     1  1  ;  % evening & inactive → dimmer MEDIUM
    0    0    3    2    0      0    0    0    1     1  1  ;  % morning & bright  → dimmer OFF
    0    0    0    3    0      0    0    0    1     1  1  ;  % afternoon         → dimmer OFF
    % --- Activity-based ---
    4    0    0    0    3      0    4    0    0     1  1  ;  % warm & active  → fan HIGH
    2    0    0    0    1      3    0    0    0     1  1  ;  % cool & inactive → heater MEDIUM
    0    0    0    0    3      1    0    0    0     1  1  ;  % active          → heater OFF
    % --- Compound comfort ---
    3    2    0    0    0      0    1    0    0     1  1  ;  % comfort & normal → fan OFF
    3    3    0    0    0      0    2    0    0     1  1  ;  % comfort & humid  → fan LOW
    1    0    0    0    1      4    0    0    0     1  1  ;  % cold & inactive  → heater HIGH
    5    0    0    0    3      0    4    0    0     1  1  ;  % hot & active     → fan HIGH
    % --- Universal fallbacks: one per temperature zone ---
    1    0    0    0    0      4    1    0    0     1  1  ;  % cold → heater HIGH, fan OFF
    2    0    0    0    0      3    1    0    0     1  1  ;  % cool → heater MED, fan OFF
    3    0    0    0    0      1    1    0    0     1  1  ;  % comfort → heater OFF, fan OFF
    4    0    0    0    0      1    2    0    0     1  1  ;  % warm → heater OFF, fan LOW
    5    0    0    0    0      1    3    0    0     1  1  ;  % hot → heater OFF, fan MED
    % --- Fix remaining blind/dimmer gaps ---
    0    0    1    1    0      0    0    1    2     1  1  ;  % dark & night  → blind CLOSED, dimmer LOW
    0    0    1    4    0      0    0    1    2     1  1  ;  % dark & evening → blind CLOSED, dimmer LOW
    0    0    1    2    0      0    0    0    2     1  1  ;  % dark & morning → dimmer LOW
];

fis = addRule(fis, ruleList);
fprintf('Rule base: %d rules defined.\n', numel(fis.Rules));

%% ---------------------------------------------------------
%  SECTION 3 — Plot All Membership Functions
%% ---------------------------------------------------------

figure('Name','FLC Membership Functions','Position',[50 50 1400 900]);
varNames  = {'Temperature','Humidity','LightLevel','TimeOfDay',...
             'UserActivity','HeaterPower','FanSpeed','BlindPosition','LightDimmer'};
varTitles = {'Input: Temperature (°C)','Input: Humidity (%)','Input: Light Level (lux)',...
             'Input: Time of Day (h)','Input: User Activity (%)',...
             'Output: Heater Power (%)','Output: Fan Speed (%)',...
             'Output: Blind Position (%)','Output: Light Dimmer (%)'};

for k = 1:9
    subplot(3,3,k);
    if k <= 5
        plotmf(fis, 'input', k);
    else
        plotmf(fis, 'output', k-5);
    end
    title(varTitles{k});
    xlabel(''); ylabel('Membership');
end
sgtitle('Mamdani FLC — All Membership Functions (Smart Home)','FontSize',13,'FontWeight','bold');

%% ---------------------------------------------------------
%  SECTION 4 — Four Operational Scenarios
%% ---------------------------------------------------------

% [Temp  Hum  Light  ToD  Activity]
scenarios = [
    12,  40,  150,   8,  20;   % Cold Morning
    32,  75,  900,  14,  60;   % Hot Humid Afternoon
    21,  45,   50,  20,  10;   % Comfortable Evening
     5,  30,   10,   2,   5;   % Cold Night
];

scenarioNames = {
    'Cold Morning (Waking Up)',...
    'Hot Humid Afternoon (Active)',...
    'Comfortable Evening (Resting)',...
    'Cold Night (Sleeping)'
};

outputNames = {'HeaterPower','FanSpeed','BlindPosition','LightDimmer'};
allOutputs  = zeros(4,4);

fprintf('\n%s\n', repmat('=',1,65));
fprintf('%-38s %8s %8s %8s %8s\n','Scenario','Heat%','Fan%','Blind%','Light%');
fprintf('%s\n', repmat('-',1,65));

warning('off', 'fuzzy:evalfis:emptyOutputFuzzySet');
for s = 1:4
    inp = scenarios(s,:);
    out = evalfis(fis, inp);
    allOutputs(s,:) = out;
    fprintf('%-38s %8.1f %8.1f %8.1f %8.1f\n', scenarioNames{s}, out(1),out(2),out(3),out(4));
end
warning('on', 'fuzzy:evalfis:emptyOutputFuzzySet');
fprintf('%s\n', repmat('=',1,65));

%% ---------------------------------------------------------
%  SECTION 5 — Grouped Bar Chart of Scenario Outputs
%% ---------------------------------------------------------

figure('Name','Scenario Outputs','Position',[50 50 1000 480]);
bar(allOutputs);
set(gca,'XTickLabel', scenarioNames,'XTickLabelRotation',15,'FontSize',9);
ylabel('Output value (%)');
title('FLC Actuator Outputs — Four Operational Scenarios');
legend(outputNames,'Location','NorthEast');
ylim([0 110]);
grid on;

%% ---------------------------------------------------------
%  SECTION 6 — Rule Activation Bar Charts
%% ---------------------------------------------------------

figure('Name','Rule Activations','Position',[50 50 1300 850]);
antNames   = {'Temp=cold','Temp=cool','Temp=comfort','Temp=warm','Temp=hot',...
              'Hum=dry','Hum=normal','Hum=humid',...
              'ToD=night','ToD=morning','ToD=afternoon','ToD=evening',...
              'Act=inactive','Act=moderate','Act=active'};
antRanges  = {[0 40],[0 40],[0 40],[0 40],[0 40],...
              [0 100],[0 100],[0 100],...
              [0 24],[0 24],[0 24],[0 24],...
              [0 100],[0 100],[0 100]};
antMFparams = {
    'trapmf',[0 0 0 15]; 'trimf',[10 18 22]; 'trimf',[20 22 25]; 'trimf',[23 28 32]; 'trapmf',[30 40 40 40];
    'trapmf',[0 0 0 30];  'trimf',[25 45 65]; 'trapmf',[60 100 100 100];
    'trapmf',[0 0 6 8];   'trimf',[6 9 12];   'trimf',[11 14 17];  'trapmf',[16 18 22 24];
    'trimf',[0 0 30];     'trimf',[20 50 80];  'trimf',[70 100 100]
};
inputVals = {scenarios(:,1), scenarios(:,1), scenarios(:,1), scenarios(:,1), scenarios(:,1),...
             scenarios(:,2), scenarios(:,2), scenarios(:,2),...
             scenarios(:,4), scenarios(:,4), scenarios(:,4), scenarios(:,4),...
             scenarios(:,5), scenarios(:,5), scenarios(:,5)};

for s = 1:4
    subplot(2,2,s);
    activations = zeros(1, numel(antNames));
    for a = 1:numel(antNames)
        x   = inputVals{a}(s);
        mfp = antMFparams{a,2};
        if strcmp(antMFparams{a,1},'trimf')
            activations(a) = trimf_val(x, mfp);
        else
            activations(a) = trapmf_val(x, mfp);
        end
    end
    sig = activations > 0.01;
    vals = activations(sig);
    lbls = antNames(sig);
    [vals_s, idx] = sort(vals, 'descend');
    lbls_s = lbls(idx);
    colors = repmat([0.27 0.51 0.71], numel(vals_s), 1);
    colors(vals_s > 0.5, :) = repmat([0.13 0.37 0.60], sum(vals_s>0.5), 1);
    barh(vals_s, 'FaceColor','flat'); hold on;
    set(gca,'YTickLabel',lbls_s,'YTick',1:numel(lbls_s),'FontSize',8);
    for b = 1:numel(vals_s)
        text(vals_s(b)+0.01, b, sprintf('%.2f',vals_s(b)),'FontSize',7,'VerticalAlignment','middle');
    end
    xlim([0 1.1]); xline(0.5,'--','Color',[0.5 0.5 0.5],'Alpha',0.5);
    xlabel('\mu'); title(scenarioNames{s},'FontSize',9);
    hold off;
end
sgtitle('Rule Antecedent Activations — 4 Scenarios','FontSize',12,'FontWeight','bold');

%% ---------------------------------------------------------
%  SECTION 7 — 3D Control Surface Plots
%% ---------------------------------------------------------

temps = 0:2:40;
hums  = 0:5:100;
acts  = 0:5:100;

% Surface 1: Temperature × Humidity → Fan Speed
fan_surf = zeros(length(temps), length(hums));
warning('off', 'fuzzy:general:warnEvaluateFIS_EmptyOutputFuzzySet');
for i = 1:length(temps)
    for j = 1:length(hums)
        out = evalfis(fis, [temps(i), hums(j), 400, 12, 40]);
        fan_surf(i,j) = out(2);
    end
end
warning('on', 'fuzzy:general:warnEvaluateFIS_EmptyOutputFuzzySet');

% Surface 2: Temperature × UserActivity → Heater Power
heater_surf = zeros(length(temps), length(acts));
warning('off', 'fuzzy:general:warnEvaluateFIS_EmptyOutputFuzzySet');
for i = 1:length(temps)
    for j = 1:length(acts)
        out = evalfis(fis, [temps(i), 45, 400, 12, acts(j)]);
        heater_surf(i,j) = out(1);
    end
end
warning('on', 'fuzzy:general:warnEvaluateFIS_EmptyOutputFuzzySet');

figure('Name','Control Surfaces','Position',[50 50 1200 520]);

subplot(1,2,1);
[H_grid, T_grid] = meshgrid(hums, temps);
surf(H_grid, T_grid, fan_surf, 'EdgeColor','none');
colormap(subplot(1,2,1), cool);
xlabel('Humidity (%)'); ylabel('Temperature (°C)'); zlabel('Fan Speed (%)');
title('Surface 1: Temp × Humidity \rightarrow Fan Speed');
view(45, 30); grid on; colorbar;

subplot(1,2,2);
[A_grid, T_grid2] = meshgrid(acts, temps);
surf(A_grid, T_grid2, heater_surf, 'EdgeColor','none');
colormap(subplot(1,2,2), hot);
xlabel('User Activity (%)'); ylabel('Temperature (°C)'); zlabel('Heater Power (%)');
title('Surface 2: Temp × Activity \rightarrow Heater Power');
view(45, 30); grid on; colorbar;

sgtitle('Mamdani FLC — Control Surface Plots','FontSize',12,'FontWeight','bold');

%% ---------------------------------------------------------
%  SECTION 8 — View FIS in Fuzzy Logic Designer (optional)
%% ---------------------------------------------------------

fprintf('\nTo open the FLC in the interactive Fuzzy Logic Designer:\n');
fprintf('  >> fuzzyLogicDesigner(fis)\n\n');
fprintf('To open Rule Viewer for live simulation:\n');
fprintf('  >> ruleview(fis)\n\n');
fprintf('To open Surface Viewer:\n');
fprintf('  >> surfview(fis)\n\n');

%% ---------------------------------------------------------
%  LOCAL HELPER FUNCTIONS
%% ---------------------------------------------------------

function y = trimf_val(x, params)
    a = params(1); b = params(2); c = params(3);
    if x <= a || x >= c
        y = 0;
    elseif x < b
        y = (x - a) / (b - a);
    elseif x > b
        y = (c - x) / (c - b);
    else
        y = 1;
    end
end

function y = trapmf_val(x, params)
    a = params(1); b = params(2); c = params(3); d = params(4);
    if x <= a || x >= d
        y = 0;
    elseif x >= b && x <= c
        y = 1;
    elseif x < b
        y = (x - a) / (b - a + eps);
    else
        y = (d - x) / (d - c + eps);
    end
end

%% ---------------------------------------------------------
%  SECTION 9 — Save All Figures as Pictures
%% ---------------------------------------------------------

saveDir = 'FLC_Figures';
if ~exist(saveDir, 'dir')
    mkdir(saveDir);
end

figNames = {
    'MembershipFunctions',
    'ScenarioOutputs',
    'RuleActivations',
    'ControlSurfaces'
    };

% Save by figure number directly (1 to 4)
for i = 1:4
    f = figure(i);
    fname = fullfile(saveDir, figNames{i});
    exportgraphics(f, [fname '.png'], 'Resolution', 300);
    fprintf('Saved: %s.png\n', fname);
end

fprintf('\nAll figures saved to folder: %s\n', saveDir);