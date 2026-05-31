%% =========================================================
%  STW7085CEM — Advanced Machine Learning
%  Task 2 | Part 3 — CEC'2005 Benchmark: GA vs PSO
%% =========================================================

clear; clc; close all;

%% SECTION 1 — CEC'2005 Benchmark Functions
F1_BIAS = -450.0;
f1 = @(x, o) sum((x(:) - o(:)).^2) + F1_BIAS;
F6_BIAS = 390.0;
f6 = @(x, o) cec_rosenbrock(x, o) + F6_BIAS;
get_shift = @(D, seed) (rand_with_seed(seed, D) * 1.8 - 0.9);

fprintf('CEC 2005 Benchmark Functions:\n');
fprintf('  F1 (Sphere)     global min = %.1f\n', F1_BIAS);
fprintf('  F6 (Rosenbrock) global min = %.1f\n', F6_BIAS);

%% SECTION 2 — Algorithm Parameters
GA_POP     = 60;
GA_GEN     = 300;
GA_CX_PROB = 0.8;
GA_MUT_P   = 0.1;
GA_ALPHA   = 0.5;
PSO_N    = 40;
PSO_ITER = 300;
PSO_C1   = 2.05;
PSO_C2   = 2.05;
phi      = PSO_C1 + PSO_C2;
PSO_CHI  = 2 / abs(2 - phi - sqrt(phi^2 - 4*phi));
RUNS = 15;
DIMS = [2, 10];

fprintf('\nAlgorithm budgets:\n');
fprintf('  GA : %d x %d = %d evaluations\n', GA_POP, GA_GEN, GA_POP*GA_GEN);
fprintf('  PSO: %d x %d = %d evaluations\n\n', PSO_N, PSO_ITER, PSO_N*PSO_ITER);

%% SECTION 3 — Experiments
funcs     = {f1,          f6};
funcNames = {'F1_Sphere', 'F6_Rosenbrock'};
fbiases   = [F1_BIAS,     F6_BIAS];
fseeds    = [1,           6];
bounds_D  = {[-100 100],  [-5 5]};
results   = struct();

fprintf('%-18s  %3s  %6s  |  %14s  %14s  %14s  %14s\n',...
        'Function','D','Method','Mean','Std','Best','Worst');
fprintf('%s\n', repmat('=',1,82));

for fi = 1:2
    for di = 1:length(DIMS)
        D   = DIMS(di);
        o   = get_shift(D, fseeds(fi));
        bnd = bounds_D{fi};
        lb  = bnd(1) * ones(1,D);
        ub  = bnd(2) * ones(1,D);
        func = @(x) funcs{fi}(x, o);
        for mi = 1:2
            method = {'GA','PSO'};
            run_bests = zeros(1, RUNS);
            hist_best = [];
            for r = 1:RUNS
                seed = r * 13 + D * 100 + fseeds(fi) * 1000;
                if mi == 1
                    [val, hist] = run_ga(func, lb, ub, D, GA_POP, GA_GEN, GA_CX_PROB, GA_MUT_P, GA_ALPHA, seed);
                else
                    [val, hist] = run_pso(func, lb, ub, D, PSO_N, PSO_ITER, PSO_CHI, PSO_C1, PSO_C2, seed);
                end
                run_bests(r) = val;
                if r == 1 || val <= min(run_bests(1:r-1))
                    hist_best = hist;
                end
            end
            key = sprintf('%s_D%d_%s', funcNames{fi}, D, method{mi});
            results.(key).mean  = mean(run_bests);
            results.(key).std   = std(run_bests);
            results.(key).best  = min(run_bests);
            results.(key).worst = max(run_bests);
            results.(key).all   = run_bests;
            results.(key).hist  = hist_best;
            fprintf('%-18s  %3d  %6s  |  %14.4e  %14.4e  %14.4e  %14.4e\n',...
                    funcNames{fi}, D, method{mi},...
                    results.(key).mean, results.(key).std,...
                    results.(key).best, results.(key).worst);
        end
        fprintf('%s\n', repmat('-',1,82));
    end
end

%% SECTION 4 — Summary Table
fprintf('\n\nSUMMARY TABLE\n');
fprintf('%s\n', repmat('=',1,82));
fprintf('%-18s  %3s  %6s  %12s  %12s  %12s  %12s\n',...
        'Function','D','Method','Mean','Std','Best','Worst');
fprintf('%s\n', repmat('-',1,82));
for fi = 1:2
    for di = 1:length(DIMS)
        D = DIMS(di);
        for mi = 1:2
            method = {'GA','PSO'};
            key = sprintf('%s_D%d_%s', funcNames{fi}, D, method{mi});
            r   = results.(key);
            fprintf('%-18s  %3d  %6s  %12.4e  %12.4e  %12.4e  %12.4e\n',...
                    funcNames{fi}, D, method{mi}, r.mean, r.std, r.best, r.worst);
        end
    end
    fprintf('%s\n', repmat('-',1,82));
end

%% SECTION 5 — Convergence Curves
figure('Name','CEC2005 Convergence','Position',[50 50 1300 900]);
colors = {'b','r'};
styles = {'-','--'};
for fi = 1:2
    for di = 1:length(DIMS)
        D = DIMS(di);
        subplot(2, 2, (fi-1)*2 + di);
        hold on;
        for mi = 1:2
            method = {'GA','PSO'};
            key  = sprintf('%s_D%d_%s', funcNames{fi}, D, method{mi});
            hist = results.(key).hist;
            plot(0:length(hist)-1, hist, [colors{mi} styles{mi}],...
                 'LineWidth', 1.8, 'DisplayName', method{mi});
        end
        yline(fbiases(fi), 'k:', 'LineWidth', 1.2,...
              'DisplayName', sprintf('Global min = %.0f', fbiases(fi)));
        xlabel('Iteration / Generation');
        ylabel('Best Fitness');
        title(sprintf('%s  |  D = %d', funcNames{fi}, D));
        legend('Location','NorthEast','FontSize',9);
        grid on;
    end
end
sgtitle("CEC'2005 — GA vs PSO Convergence (best of 15 runs)",'FontSize',13,'FontWeight','bold');

%% SECTION 6 — Box Plots (no toolbox required)
figure('Name','CEC2005 Box Plots','Position',[50 50 1200 800]);

box_colors = [0.27 0.51 0.71;
              0.84 0.19 0.15];

plot_idx = 0;
for fi = 1:2
    for di = 1:length(DIMS)
        D = DIMS(di);
        plot_idx = plot_idx + 1;
        subplot(2, 2, plot_idx);
        hold on;

        ga_key  = sprintf('%s_D%d_GA',  funcNames{fi}, D);
        pso_key = sprintf('%s_D%d_PSO', funcNames{fi}, D);
        datasets = {results.(ga_key).all(:), results.(pso_key).all(:)};
        labels   = {'GA', 'PSO'};

        for k = 1:2
            d   = sort(datasets{k});
            med = median(d);
            q1  = median(d(d <= med));
            q3  = median(d(d >= med));
            iqr_val  = q3 - q1;
            lo_whisk = max(min(d), q1 - 1.5*iqr_val);
            hi_whisk = min(max(d), q3 + 1.5*iqr_val);
            outliers = d(d < lo_whisk | d > hi_whisk);

            xc = k;
            hw = 0.3;
            c  = box_colors(k,:);

            % Box
            patch([xc-hw, xc+hw, xc+hw, xc-hw, xc-hw], ...
                  [q1, q1, q3, q3, q1], c, ...
                  'FaceAlpha', 0.5, 'EdgeColor', c, 'LineWidth', 1.5);
            % Median
            line([xc-hw, xc+hw], [med, med], 'Color', 'k', 'LineWidth', 2.5);
            % Whiskers
            line([xc, xc], [lo_whisk, q1], 'Color', c, 'LineWidth', 1.5);
            line([xc, xc], [q3, hi_whisk], 'Color', c, 'LineWidth', 1.5);
            % Caps
            line([xc-hw/2, xc+hw/2], [lo_whisk, lo_whisk], 'Color', c, 'LineWidth', 1.5);
            line([xc-hw/2, xc+hw/2], [hi_whisk, hi_whisk], 'Color', c, 'LineWidth', 1.5);
            % Outliers
            if ~isempty(outliers)
                scatter(xc*ones(size(outliers)), outliers, 40, c, 'o', 'filled');
            end
        end

        xlim([0.5, 2.5]);
        xticks([1 2]);
        xticklabels(labels);
        ylabel('Final Objective Value');
        title(sprintf('%s  |  D = %d', funcNames{fi}, D));
        grid on;
        hold off;
    end
end
sgtitle("CEC'2005 — Distribution of 15 Independent Runs",'FontSize',13,'FontWeight','bold');

%% =========================================================
%  LOCAL FUNCTIONS
%% =========================================================

function val = cec_rosenbrock(x, o)
    z = x(:) - o(:) + 1;
    val = sum(100*(z(1:end-1).^2 - z(2:end)).^2 + (z(1:end-1) - 1).^2);
end

function v = rand_with_seed(seed, D)
    rng(2005 + seed);
    v = rand(1, D);
end

function [best_val, best_hist] = run_ga(func, lb, ub, D, pop_size, generations, cx_prob, mut_prob, alpha, seed)
    rng(seed);
    range = ub - lb;
    pop  = repmat(lb, pop_size, 1) + rand(pop_size, D) .* repmat(range, pop_size, 1);
    fits = arrayfun(@(i) func(pop(i,:)), 1:pop_size);
    [bv, bi]  = min(fits);
    bs        = pop(bi,:);
    best_hist = bv;
    for g = 1:generations
        new_pop = bs;
        while size(new_pop,1) < pop_size
            t1 = randperm(pop_size, 3); [~,w1] = min(fits(t1)); p1 = pop(t1(w1),:);
            t2 = randperm(pop_size, 3); [~,w2] = min(fits(t2)); p2 = pop(t2(w2),:);
            if rand() < cx_prob
                d  = abs(p1 - p2);
                lo_cx = min(p1,p2) - alpha*d;
                hi_cx = max(p1,p2) + alpha*d;
                child = lo_cx + rand(1,D).*(hi_cx - lo_cx);
            else
                child = p1;
            end
            mask = rand(1,D) < mut_prob;
            child(mask) = child(mask) + randn(1,sum(mask)).*(0.5*range(mask));
            child = max(lb, min(ub, child));
            new_pop = [new_pop; child]; %#ok<AGROW>
        end
        pop  = new_pop(1:pop_size,:);
        fits = arrayfun(@(i) func(pop(i,:)), 1:pop_size);
        [gv, gi] = min(fits);
        if gv < bv; bv = gv; bs = pop(gi,:); end
        best_hist(end+1) = bv; %#ok<AGROW>
    end
    best_val = bv;
end

function [best_val, best_hist] = run_pso(func, lb, ub, D, n_particles, iterations, chi, c1, c2, seed)
    rng(seed);
    range     = ub - lb;
    pos       = repmat(lb, n_particles, 1) + rand(n_particles, D) .* repmat(range, n_particles, 1);
    vel       = (rand(n_particles, D) - 0.5) .* repmat(range, n_particles, 1);
    pbest_pos = pos;
    pbest_val = arrayfun(@(i) func(pos(i,:)), 1:n_particles);
    [gv, gi]  = min(pbest_val);
    gp        = pbest_pos(gi,:);
    best_hist = gv;
    for t = 1:iterations
        r1  = rand(n_particles, D);
        r2  = rand(n_particles, D);
        vel = chi * (vel + c1*r1.*(pbest_pos - pos) + c2*r2.*(repmat(gp,n_particles,1) - pos));
        pos = pos + vel;
        pos = max(repmat(lb,n_particles,1), min(repmat(ub,n_particles,1), pos));
        fv  = arrayfun(@(i) func(pos(i,:)), 1:n_particles);
        imp = fv < pbest_val;
        pbest_pos(imp,:) = pos(imp,:);
        pbest_val(imp)   = fv(imp);
        [mv, mi] = min(pbest_val);
        if mv < gv; gv = mv; gp = pbest_pos(mi,:); end
        best_hist(end+1) = gv; %#ok<AGROW>
    end
    best_val = gv;
end

%% SECTION 7 — Save Figures
save_dir3 = fullfile(pwd, 'CEC2005_Figures');
if ~exist(save_dir3, 'dir')
    mkdir(save_dir3);
end

exportgraphics(figure(1), fullfile(save_dir3, 'CEC2005_Convergence.png'), 'Resolution', 300);
exportgraphics(figure(2), fullfile(save_dir3, 'CEC2005_BoxPlots.png'),    'Resolution', 300);

fprintf('\nFigures saved to: %s\n', save_dir3);