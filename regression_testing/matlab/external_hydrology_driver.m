function external_hydrology_driver(inputDir, outDir, supportDir)
% Legacy MATLAB FSP "Load External Hydrologic Model" path, run headless for
% regression_testing/external_hydrology_regression.py. Run it in MATLAB R2012b,
% the version the legacy tool was compiled with: griddata's triangulation and
% unique's index order both changed in later releases.
%
% Each step copies the legacy code, cited by file and line under
% reference_old_code/:
%   reader      data entry functions/dataentryHydrology.m:224-227 (textscan, 1 header line)
%   parser      support code/SpreadsheetStrings2HydrologyData.m (called as is)
%   year snap   callbackFunctions/sldrcall.m:4-22
%   pressure    @surfaceviz/calcengine.m:108-118 (griddata at fault centres)
%   geo CDF     @surfaceviz/callrunmc.m:73-78 (ecdf, negative x clipped to 0)
%   FSP         technical code/calcFaultFSP.m:24-47 (probabilistic-geomechanics branch;
%               an imported model's hydrology "line" is [ppf; ppf], callRunHydro_mc.m:54)
%
% Inputs in inputDir:
%   faults_xy.csv                     header + x_km,y_km per fault (fault centres)
%   geomechanics_slip_pressures.csv   header + fault_index,slip_pressure (MC draws, psi)
%   probe_points_xy.csv               header + x_km,y_km (dense check points)
%   <case>_model.csv                  header + East km,North km,Change in PSI,Year
% Outputs in outDir, per case:
%   <case>_pressure_fsp.csv           year,fault_index,pressure_psi,fsp
%   <case>_year_snap.csv              requested_year,snapped_year
%   <case>_probe_pressure.csv         year,probe_index,pressure_psi

addpath(supportDir);
faults = csvread(fullfile(inputDir, 'faults_xy.csv'), 1, 0);
geo = csvread(fullfile(inputDir, 'geomechanics_slip_pressures.csv'), 1, 0);
probes = csvread(fullfile(inputDir, 'probe_points_xy.csv'), 1, 0);
nf = size(faults, 1);

% Geomechanics CDF per fault (callrunmc.m), then calcFaultFSP's unique().
presCDFs = cell(nf, 1);
probCDFs = cell(nf, 1);
for k = 1:nf
    [f, x] = ecdf(geo(geo(:, 1) == k, 2));
    x(x < 0) = 0;
    presCDF = x;
    probCDF = f;
    [~, ix] = unique(presCDF);
    presCDFs{k} = presCDF(ix);
    probCDFs{k} = probCDF(ix);
end

files = dir(fullfile(inputDir, '*_model.csv'));
for m = 1:numel(files)
    caseName = strrep(files(m).name, '_model.csv', '');
    hDV = RegressionHDV();
    hDV.data = struct();
    hDV.data.reservoir = struct();
    hDV.data.reservoir.loadedHeaderLines = 1;   % setupdata.m:41
    hDV.data.reservoir.importHydrology = 1;

    fid44 = fopen(fullfile(inputDir, files(m).name));
    readInData = textscan(fid44, '%s%s%s%s', 'Delimiter', ',', ...
        'Headerlines', hDV.data.reservoir.loadedHeaderLines, 'multipledelimsasone', true);
    fclose(fid44);
    hDV.data.reservoir.stringsImportedHydrology = [readInData{:, :}];
    SpreadsheetStrings2HydrologyData(hDV.data.reservoir.stringsImportedHydrology, hDV);
    numbersImportedHydrology = hDV.data.reservoir.numbersImportedHydrology;
    years = hDV.data.reservoir.yearsRepresentedHydroImport;

    % Year slider (callbackcalc.m:56-63 range, sldrcall.m snapping) for every
    % whole year the slider can show.
    fidSnap = fopen(fullfile(outDir, [caseName '_year_snap.csv']), 'w');
    fprintf(fidSnap, 'requested_year,snapped_year\n');
    for requested = floor(min(years)):floor(max(years))
        fprintf(fidSnap, '%d,%.16g\n', requested, snap_year(requested, years, min(years), max(years)));
    end
    fclose(fidSnap);

    fidProbe = fopen(fullfile(outDir, [caseName '_probe_pressure.csv']), 'w');
    fprintf(fidProbe, 'year,probe_index,pressure_psi\n');
    for yi = 1:numel(years)
        thisYearData = numbersImportedHydrology(numbersImportedHydrology(:, 4) == years(yi), :);
        pp = griddata(thisYearData(:, 1), thisYearData(:, 2), thisYearData(:, 3), probes(:, 1), probes(:, 2));
        for j = 1:numel(pp)
            fprintf(fidProbe, '%.16g,%d,%.17g\n', years(yi), j, pp(j));
        end
    end
    fclose(fidProbe);

    fidOut = fopen(fullfile(outDir, [caseName '_pressure_fsp.csv']), 'w');
    fprintf(fidOut, 'year,fault_index,pressure_psi,fsp\n');
    for yi = 1:numel(years)
        ts = years(yi);
        thisYearData = numbersImportedHydrology(numbersImportedHydrology(:, 4) == ts, :);
        thisYearX = thisYearData(:, 1);
        thisYearY = thisYearData(:, 2);
        thisYearPSI = thisYearData(:, 3);
        ppOnFault = griddata(thisYearX, thisYearY, thisYearPSI, faults(:, 1), faults(:, 2));
        for j = 1:nf
            presCDF = presCDFs{j};
            probCDF = probCDFs{j};
            thisFaultHydroPressures = [ppOnFault(j); ppOnFault(j)];
            if length(presCDF) == 1
                fsp = double(~(ppOnFault(j) < presCDF));
            else
                thisFaultProbsToAverage = zeros(length(thisFaultHydroPressures), 1);
                for jj45 = 1:length(thisFaultHydroPressures)
                    thisFaultProbsToAverage(jj45, 1) = interp1(presCDF, probCDF, ...
                        thisFaultHydroPressures(jj45), 'nearest', 'extrap');
                end
                fsp = mean(thisFaultProbsToAverage);
            end
            fprintf(fidOut, '%.16g,%d,%.17g,%.17g\n', ts, j, ppOnFault(j), fsp);
        end
    end
    fclose(fidOut);
end
end

function val = snap_year(val, yearsRepresented, mival, mxval)
% sldrcall.m:4-22, verbatim apart from the slider handle.
val = floor(val);
if ~any(yearsRepresented == val)
    sotredYears = sort([yearsRepresented; val]);
    idx = find(sotredYears == val);
    if idx ~= length(sotredYears) - 1 % if not last entry
        val = sotredYears(idx + 1); % go one model later
    else
        val = sotredYears(idx - 1); % go one model earlier
    end
end
if val < mival
    val = mival;
elseif val > mxval
    val = mxval;
end
end
