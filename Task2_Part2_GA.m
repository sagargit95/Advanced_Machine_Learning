%% =========================================================
%  STW7085CEM — Advanced Machine Learning
%  Task 2 | Part 2 — GA Optimisation of FLC Membership Functions
%
%  Requirements: MATLAB Fuzzy Logic Toolbox
%  Optimises the peak positions of 16 triangular MFs using a
%  real-coded Genetic Algorithm (tournament selection, BLX
%  crossover, Gaussian mutation, elitism).
%% =========================================================

clear; clc; close all;
rng(42);

%% ---------------------------------------------------------
%  SECTION 1 — Generate Expert Training Dataset (120 samples)
%% ---------------------------------------------------------

rng(0);
N = 120;
data = zeros(N, 7);
for i = 1:N
    temp  = rand() * 40;
    hum   = rand() * 100;
    light = rand() * 1000;
    tod   = rand() * 24;
    act   = rand() * 100;
    % Expert rule-based target formulas
    heater_target = max(0, min(100, (20 - temp) * 5));
    fan_target    = max(0, min(100, (temp - 20) * 2 + (hum - 50) * 0.5));
    data(i,:) = [temp, hum, light, tod, act, heater_target, fan_target];
end

X       = data(:, 1:5);
Y_heat  = data(:, 6);
Y_fan   = data(:, 7);
fprintf('Training data ready: %d samples, 5 inputs, 2 expert outputs.\n', N);

%% ---------------------------------------------------------
%  SECTION 2 — Chromosome Definition and Bounds
%
%  16-gene real-valued chromosome:
%  Genes  1-5  : peak temperatures (°C) for cold,cool,comfort,warm,hot
%  Genes  6-8  : peak humidity (%) for dry, normal, humid
%  Genes  9-12 : heater output peaks (%) for off,low,medium,high
%  Genes 13-16 : fan output peaks (%) for off,low,medium,high
%% ---------------------------------------------------------

CHROM_LEN = 16;
LB = [0,  12, 18, 25, 33,   0,  35, 70,   0, 20, 50, 80,   0, 20, 50, 80];
UB = [8,  20, 26, 32, 40,  20,  55,100,  10, 40, 70,100,  10, 40, 70,100];

fprintf('Chromosome length = %d genes.\n', CHROM_LEN);

%% ---------------------------------------------------------
%  SECTION 3 — FLC Builder Function
%% ---------------------------------------------------------
% (Defined as a local function at the bottom of this script)

%% ---------------------------------------------------------
%  SECTION 4 — Fitness Evaluation (Negative MAE)
%% ---------------------------------------------------------
% (Defined as a local function at the bottom of this script)

%% ---------------------------------------------------------
%  SECTION 5 — Evaluate Default (Hand-Designed) Chromosome
%% ---------------------------------------------------------

default_chrom = [4, 18, 22, 28, 37, ...   % temperature peaks
                 15, 45, 80,          ...   % humidity peaks
                 5,  30, 60, 90,      ...   % heater peaks
                 5,  30, 60, 90];           % fan peaks

default_fit = evaluate_fitness(default_chrom, X, Y_heat, Y_fan);
fprintf('Default (hand-designed) MAE = %.2f\n\n', -default_fit);

%% ---------------------------------------------------------
%  SECTION 6 — Genetic Algorithm  (fixed)
%% ---------------------------------------------------------

POP_SIZE    = 50;
GENERATIONS = 40;
CX_PROB     = 0.8;
MUT_PROB    = 0.05;   % was 0.15 — reduced to ~0.8 mutations/child
MUT_SIGMA   = 0.05;   % was 0.15 — smaller step size
TOURN_SIZE  = 3;
ALPHA_BLX   = 0.3;    % was 0.5 — less aggressive exploration

% Initialise population with VALID chromosomes only
pop = zeros(POP_SIZE, CHROM_LEN);
for k = 1:POP_SIZE
    pop(k,:) = safe_random_chrom(LB, UB);
end

best_fit_hist = zeros(GENERATIONS, 1);
avg_fit_hist  = zeros(GENERATIONS, 1);
best_fit      = -inf;
best_chrom    = [];

fprintf('%-5s  %-12s  %-12s\n', 'Gen', 'Best MAE', 'Avg MAE');
fprintf('%s\n', repmat('-', 35, 1));

for gen = 1:GENERATIONS
    fits = zeros(POP_SIZE, 1);
    for k = 1:POP_SIZE
        fits(k) = evaluate_fitness(pop(k,:), X, Y_heat, Y_fan);
    end

    % Exclude crashed individuals (-1e6) from avg
    valid_fits = fits(fits > -1e5);
    if isempty(valid_fits), valid_fits = fits; end

    [gen_best, best_idx] = max(fits);
    best_fit_hist(gen) = gen_best;
    avg_fit_hist(gen)  = mean(valid_fits);

    if gen_best > best_fit
        best_fit   = gen_best;
        best_chrom = pop(best_idx, :);
    end

    fprintf('%5d  %12.4f  %12.4f\n', gen, -gen_best, -mean(valid_fits));

    % Elitism: keep best
    new_pop = pop(best_idx, :);

    while size(new_pop, 1) < POP_SIZE
        p1 = tournament_select(pop, fits, TOURN_SIZE);
        p2 = tournament_select(pop, fits, TOURN_SIZE);

        % BLX crossover with tighter alpha
        if rand() < CX_PROB
            d      = abs(p1 - p2);
            lo_cx  = min(p1, p2) - ALPHA_BLX * d;
            hi_cx  = max(p1, p2) + ALPHA_BLX * d;
            child1 = lo_cx + rand(1, CHROM_LEN) .* (hi_cx - lo_cx);
            child2 = lo_cx + rand(1, CHROM_LEN) .* (hi_cx - lo_cx);
        else
            child1 = p1;
            child2 = p2;
        end

        % Clip first, then mutate
        child1 = max(LB, min(UB, child1));
        child2 = max(LB, min(UB, child2));

        % Gaussian mutation
        for ci = 1:2
            c = [child1; child2];
            c = c(ci,:);
            for g = 1:CHROM_LEN
                if rand() < MUT_PROB
                    c(g) = c(g) + randn() * MUT_SIGMA * (UB(g) - LB(g));
                end
            end
            c = max(LB, min(UB, c));
            new_pop = [new_pop; c]; %#ok<AGROW>
        end
    end
    pop = new_pop(1:POP_SIZE, :);
end

%% ---------------------------------------------------------
%  SECTION 7 — Per-Output MAE Breakdown
%% ---------------------------------------------------------

[h_def, f_def] = predict_outputs(default_chrom, X, Y_heat, Y_fan);
[h_opt, f_opt] = predict_outputs(best_chrom,    X, Y_heat, Y_fan);

mae_h_def = mean(abs(h_def - Y_heat));
mae_f_def = mean(abs(f_def - Y_fan));
mae_h_opt = mean(abs(h_opt - Y_heat));
mae_f_opt = mean(abs(f_opt - Y_fan));

fprintf('%-20s  %-12s  %-12s  %-10s\n','Output','Default MAE','Optimised MAE','Reduction');
fprintf('%-20s  %-12.2f  %-12.2f  %-10.1f%%\n','HeaterPower', mae_h_def, mae_h_opt,...
        (mae_h_def-mae_h_opt)/mae_h_def*100);
fprintf('%-20s  %-12.2f  %-12.2f  %-10.1f%%\n','FanSpeed',    mae_f_def, mae_f_opt,...
        (mae_f_def-mae_f_opt)/mae_f_def*100);
fprintf('%-20s  %-12.2f  %-12.2f  %-10.1f%%\n','Combined',    mae_h_def+mae_f_def,...
        mae_h_opt+mae_f_opt, (mae_h_def+mae_f_def-mae_h_opt-mae_f_opt)/(mae_h_def+mae_f_def)*100);

fprintf('\nBest chromosome:\n');
fprintf('  Temp peaks   : [%.2f  %.2f  %.2f  %.2f  %.2f]\n', best_chrom(1:5));
fprintf('  Hum  peaks   : [%.2f  %.2f  %.2f]\n',              best_chrom(6:8));
fprintf('  Heater peaks : [%.2f  %.2f  %.2f  %.2f]\n',        best_chrom(9:12));
fprintf('  Fan   peaks  : [%.2f  %.2f  %.2f  %.2f]\n',        best_chrom(13:16));

%% ---------------------------------------------------------
%  SECTION 8 — Convergence Plot
%% ---------------------------------------------------------

figure('Name','GA Convergence','Position',[50 50 900 480]);
hold on;
plot(1:GENERATIONS, -best_fit_hist, 'b-o', 'MarkerSize', 4, 'LineWidth', 1.8, ...
     'DisplayName', 'Best MAE');
plot(1:GENERATIONS, -avg_fit_hist,  'r--', 'LineWidth', 1.5, ...
     'DisplayName', 'Avg MAE');
yline(-default_fit, 'g:', 'LineWidth', 1.5, ...
      'DisplayName', sprintf('Default MAE = %.1f', -default_fit));
xlabel('Generation');
ylabel('MAE (lower = better)');
title('Genetic Algorithm Convergence — FLC Membership Function Optimisation');
legend('Location', 'NorthEast');
grid on;

%% ---------------------------------------------------------
%  SECTION 9 — Before / After Comparison (first 30 samples)
%% ---------------------------------------------------------

n_show = 30;
figure('Name','Before-After Comparison','Position',[50 50 1100 500]);

subplot(1,2,1);
plot(1:n_show, Y_heat(1:n_show),  'k-',  'LineWidth',1.5, 'DisplayName','Expert');  hold on;
plot(1:n_show, h_def(1:n_show),   'r--', 'LineWidth',1.2, 'DisplayName','Default FLC');
plot(1:n_show, h_opt(1:n_show),   'b-',  'LineWidth',1.2, 'DisplayName','Optimised FLC');
xlabel('Sample'); ylabel('Heater Power (%)');
title(sprintf('Heater Power | Default MAE=%.1f → Optimised MAE=%.1f', mae_h_def, mae_h_opt));
legend('Location','NorthWest'); grid on;

subplot(1,2,2);
plot(1:n_show, Y_fan(1:n_show),   'k-',  'LineWidth',1.5, 'DisplayName','Expert');  hold on;
plot(1:n_show, f_def(1:n_show),   'r--', 'LineWidth',1.2, 'DisplayName','Default FLC');
plot(1:n_show, f_opt(1:n_show),   'b-',  'LineWidth',1.2, 'DisplayName','Optimised FLC');
xlabel('Sample'); ylabel('Fan Speed (%)');
title(sprintf('Fan Speed | Default MAE=%.1f → Optimised MAE=%.1f', mae_f_def, mae_f_opt));
legend('Location','NorthWest'); grid on;

sgtitle('Default vs GA-Optimised FLC — Output Predictions','FontSize',12,'FontWeight','bold');

%% =========================================================
%  LOCAL FUNCTIONS
%% =========================================================

function fis = build_flc_from_chrom(chrom)
% Build a simplified 2-input, 2-output Mamdani FIS from a 16-gene chromosome.
    p = num2cell(chrom);
    [tC,tCo,tCom,tW,tH, hD,hN,hHu, xO,xL,xM,xHi, fO,fL,fM,fHi] = deal(p{:});

    fis = mamfis('Name','GA_FLC');

    % Temperature input
    fis = addInput(fis, [0 40], 'Name', 'Temperature');
    fis = addMF(fis,'Temperature','trimf',[0    tC   tCo], 'Name','cold');
    fis = addMF(fis,'Temperature','trimf',[tC   tCo  tCom],'Name','cool');
    fis = addMF(fis,'Temperature','trimf',[tCo  tCom tW],  'Name','comfort');
    fis = addMF(fis,'Temperature','trimf',[tCom tW   tH],  'Name','warm');
    fis = addMF(fis,'Temperature','trimf',[tW   tH   40],  'Name','hot');

    % Humidity input
    fis = addInput(fis, [0 100], 'Name', 'Humidity');
    fis = addMF(fis,'Humidity','trimf',[0   hD   hN], 'Name','dry');
    fis = addMF(fis,'Humidity','trimf',[hD  hN   hHu],'Name','normal');
    fis = addMF(fis,'Humidity','trimf',[hN  hHu  100],'Name','humid');

    % HeaterPower output
    fis = addOutput(fis, [0 100], 'Name', 'HeaterPower');
    fis = addMF(fis,'HeaterPower','trimf',[0   xO  xL],  'Name','off');
    fis = addMF(fis,'HeaterPower','trimf',[xO  xL  xM],  'Name','low');
    fis = addMF(fis,'HeaterPower','trimf',[xL  xM  xHi], 'Name','medium');
    fis = addMF(fis,'HeaterPower','trimf',[xM  xHi 100], 'Name','high');

    % FanSpeed output
    fis = addOutput(fis, [0 100], 'Name', 'FanSpeed');
    fis = addMF(fis,'FanSpeed','trimf',[0   fO  fL],  'Name','off');
    fis = addMF(fis,'FanSpeed','trimf',[fO  fL  fM],  'Name','low');
    fis = addMF(fis,'FanSpeed','trimf',[fL  fM  fHi], 'Name','medium');
    fis = addMF(fis,'FanSpeed','trimf',[fM  fHi 100], 'Name','high');

    % 15-rule base — every temperature region fires at least one fan rule
    ruleList = [
        1 0  4 0  1 1;   % cold        → heater HIGH,  fan –
        2 0  3 0  1 1;   % cool        → heater MEDIUM, fan –
        3 0  1 0  1 1;   % comfort     → heater OFF,   fan –
        4 0  0 3  1 1;   % warm        → fan MEDIUM
        5 0  0 4  1 1;   % hot         → fan HIGH
        5 0  1 0  1 1;   % hot         → heater OFF
        1 0  0 1  1 1;   % cold        → fan OFF
        5 3  0 4  1 1;   % hot & humid → fan HIGH
        1 1  4 0  1 1;   % cold & dry  → heater HIGH
        0 2  0 2  1 1;   % normal hum  → fan LOW
        2 0  0 1  1 1;   % cool        → fan OFF
        3 0  0 2  1 1;   % comfort     → fan LOW
        3 3  0 3  1 1;   % comfort & humid → fan MEDIUM
        4 0  2 0  1 1;   % warm        → heater LOW
        2 3  0 2  1 1;   % cool & humid → fan LOW
    ];
    fis = addRule(fis, ruleList);
end

function fit = evaluate_fitness(chrom, X, Y_heat, Y_fan)
    try
        fis = build_flc_from_chrom(chrom);
        out = evalfis(fis, X(:,1:2));
        mae = mean(abs(out(:,1) - Y_heat)) + mean(abs(out(:,2) - Y_fan));
        fit = -mae;
    catch
        fit = -1e6;
    end
end

function [h_pred, f_pred] = predict_outputs(chrom, X, Y_heat, Y_fan)  %#ok<INUSD>
    fis    = build_flc_from_chrom(chrom);
    out    = evalfis(fis, X(:,1:2));
    h_pred = out(:,1);
    f_pred = out(:,2);
end

function winner = tournament_select(pop, fits, k)
idx    = randperm(size(pop,1), k);
[~,w]  = max(fits(idx));
winner = pop(idx(w), :);
end

function chrom = safe_random_chrom(LB, UB)
% Generate a random chromosome guaranteed to have ordered MF peaks.
chrom = LB + rand(1, numel(LB)) .* (UB - LB);
chrom(1:5)   = sort(chrom(1:5));    % temperature peaks
chrom(6:8)   = sort(chrom(6:8));    % humidity peaks
chrom(9:12)  = sort(chrom(9:12));   % heater peaks
chrom(13:16) = sort(chrom(13:16));  % fan peaks
end

%% ---------------------------------------------------------
%  SECTION 8 — Create Output Folder & Save Figures
%% ---------------------------------------------------------

output_dir = fullfile(pwd, 'GA_Figures');
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
    fprintf('Created output folder: %s\n', output_dir);
else
    fprintf('Output folder already exists: %s\n', output_dir);
end

%% ---------------------------------------------------------
%  SECTION 9 — Convergence Plot  (saved)
%% ---------------------------------------------------------

fig1 = figure('Name','GA Convergence','Position',[50 50 900 480]);
hold on;
plot(1:GENERATIONS, -best_fit_hist, 'b-o', 'MarkerSize', 4, 'LineWidth', 1.8, ...
    'DisplayName', 'Best MAE');
plot(1:GENERATIONS, -avg_fit_hist,  'r--', 'LineWidth', 1.5, ...
    'DisplayName', 'Avg MAE');
yline(-default_fit, 'g:', 'LineWidth', 1.5, ...
    'DisplayName', sprintf('Default MAE = %.1f', -default_fit));
xlabel('Generation');
ylabel('MAE (lower = better)');
title('Genetic Algorithm Convergence — FLC Membership Function Optimisation');
legend('Location', 'NorthEast');
grid on;

saveas(fig1, fullfile(output_dir, 'GA_Convergence.png'));
fprintf('Saved: GA_Convergence.png\n');

%% ---------------------------------------------------------
%  SECTION 10 — Before / After Comparison (first 30 samples, saved)
%% ---------------------------------------------------------

n_show = 30;
fig2 = figure('Name','Before-After Comparison','Position',[50 50 1100 500]);

subplot(1,2,1);
plot(1:n_show, Y_heat(1:n_show),  'k-',  'LineWidth',1.5, 'DisplayName','Expert');  hold on;
plot(1:n_show, h_def(1:n_show),   'r--', 'LineWidth',1.2, 'DisplayName','Default FLC');
plot(1:n_show, h_opt(1:n_show),   'b-',  'LineWidth',1.2, 'DisplayName','Optimised FLC');
xlabel('Sample'); ylabel('Heater Power (%)');
title(sprintf('Heater Power | Default MAE=%.1f → Optimised MAE=%.1f', mae_h_def, mae_h_opt));
legend('Location','NorthWest'); grid on;

subplot(1,2,2);
plot(1:n_show, Y_fan(1:n_show),   'k-',  'LineWidth',1.5, 'DisplayName','Expert');  hold on;
plot(1:n_show, f_def(1:n_show),   'r--', 'LineWidth',1.2, 'DisplayName','Default FLC');
plot(1:n_show, f_opt(1:n_show),   'b-',  'LineWidth',1.2, 'DisplayName','Optimised FLC');
xlabel('Sample'); ylabel('Fan Speed (%)');
title(sprintf('Fan Speed | Default MAE=%.1f → Optimised MAE=%.1f', mae_f_def, mae_f_opt));
legend('Location','NorthWest'); grid on;

sgtitle('Default vs GA-Optimised FLC — Output Predictions','FontSize',12,'FontWeight','bold');

saveas(fig2, fullfile(output_dir, 'Before_After_Comparison.png'));
fprintf('Saved: Before_After_Comparison.png\n');

fprintf('\nAll figures saved to: %s\n', output_dir);

%% ---------------------------------------------------------
%  SAVE ALL OPEN FIGURES
%% ---------------------------------------------------------

fig_handles = findall(0, 'Type', 'figure');
for i = 1:numel(fig_handles)
    fig = fig_handles(i);
    fig_name = get(fig, 'Name');
    if isempty(fig_name)
        fig_name = sprintf('Figure_%d', get(fig, 'Number'));
    end
    % Remove special characters from filename
    fig_name = regexprep(fig_name, '[^\w\s-]', '');
    fig_name = strtrim(fig_name);
    save_path = fullfile(output_dir, [fig_name, '.png']);
    saveas(fig, save_path);
    fprintf('Saved: %s.png\n', fig_name);
end
fprintf('\nAll figures saved to: %s\n', output_dir);