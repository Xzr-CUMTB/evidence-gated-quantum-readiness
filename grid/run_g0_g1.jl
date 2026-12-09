using PowerModels
using JuMP
using HiGHS
using SCIP
using SHA
using Dates
using Logging
using Printf

const MOI = JuMP.MOI
Logging.disable_logging(Logging.Info)

const ROOT = normpath(joinpath(@__DIR__, ".."))
const EXT_ROOT = ROOT
const REPO_ROOT = joinpath(ROOT, "inputs", "pglib")
const RESULTS_ROOT = joinpath(ROOT, "results")
const RAW_RESULTS = joinpath(EXT_ROOT, "results")
mkpath(RESULTS_ROOT)
mkpath(RAW_RESULTS)

const FAMILIES = [
    ("pglib_opf_case14_ieee", "SMALL"),
    ("pglib_opf_case30_ieee", "SMALL"),
    ("pglib_opf_case57_ieee", "MEDIUM"),
    ("pglib_opf_case118_ieee", "MEDIUM"),
    ("pglib_opf_case300_ieee", "LARGE"),
    ("pglib_opf_case500_goc", "LARGE"),
]

function csv_value(x)
    if x === missing || x === nothing
        return ""
    elseif x isa Bool
        return lowercase(string(x))
    elseif x isa AbstractFloat
        return isfinite(x) ? @sprintf("%.12g", x) : string(x)
    end
    s = string(x)
    if occursin(',', s) || occursin('"', s) || occursin('\n', s) || occursin('\r', s)
        return "\"" * replace(s, "\"" => "\"\"") * "\""
    end
    return s
end

function write_csv(path, headers, rows)
    open(path, "w") do io
        println(io, join(headers, ","))
        for row in rows
            println(io, join((csv_value(get(row, h, missing)) for h in headers), ","))
        end
    end
end

function optimizer_factory()
    return optimizer_with_attributes(
        SCIP.Optimizer,
        "display/verblevel" => 0,
        "parallel/maxnthreads" => 1,
        "limits/gap" => 1.0e-6,
        "limits/time" => 300.0,
        "randomization/randomseedshift" => 0,
    )
end

function active_branch_ids(data)
    return sort([Int(b["index"]) for b in values(data["branch"]) if Int(b["br_status"]) == 1])
end

function active_bus_ids(data)
    return sort([Int(b["index"]) for b in values(data["bus"]) if Int(b["bus_type"]) != 4])
end

function component_count(data, off_ids=Set{Int}())
    buses = active_bus_ids(data)
    adjacent = Dict(i => Int[] for i in buses)
    for b in values(data["branch"])
        i = Int(b["index"])
        if Int(b["br_status"]) == 1 && !(i in off_ids)
            f, t = Int(b["f_bus"]), Int(b["t_bus"])
            if haskey(adjacent, f) && haskey(adjacent, t)
                push!(adjacent[f], t)
                push!(adjacent[t], f)
            end
        end
    end
    seen = Set{Int}()
    ncomp = 0
    for start in buses
        start in seen && continue
        ncomp += 1
        stack = [start]
        push!(seen, start)
        while !isempty(stack)
            u = pop!(stack)
            for v in adjacent[u]
                if !(v in seen)
                    push!(seen, v)
                    push!(stack, v)
                end
            end
        end
    end
    return ncomp
end

function status_feasible(status)
    return status in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL, MOI.LOCALLY_SOLVED, MOI.ALMOST_LOCALLY_SOLVED)
end

function solve_base!(pm)
    t0 = time_ns()
    result = PowerModels.optimize_model!(pm; optimizer=optimizer_factory())
    elapsed = (time_ns() - t0) / 1.0e9
    term = result["termination_status"]
    feasible = status_feasible(term) && haskey(result, "objective") && isfinite(result["objective"])
    return result, elapsed, feasible
end

function solve_topology(data, off_ids::Set{Int})
    fixed_data = deepcopy(data)
    for branch_id in off_ids
        fixed_data["branch"][string(branch_id)]["br_status"] = 0
    end
    t0 = time_ns()
    result = PowerModels.solve_dc_opf(fixed_data, optimizer_factory())
    elapsed = (time_ns() - t0) / 1.0e9
    term = result["termination_status"]
    feasible = status_feasible(term) && haskey(result, "objective") && isfinite(result["objective"])
    return result, elapsed, feasible
end

function jsonish_dispatch(result)
    !haskey(result, "solution") && return "{}"
    gens = get(result["solution"], "gen", Dict())
    parts = String[]
    for k in sort(collect(keys(gens)), by=x->parse(Int, x))
        pg = get(gens[k], "pg", NaN)
        push!(parts, "\"$(k)\":" * (isfinite(pg) ? @sprintf("%.10g", pg) : "null"))
    end
    return "{" * join(parts, ",") * "}"
end

function loading_metrics(data, result)
    if !haskey(result, "solution") || !haskey(result["solution"], "branch")
        return 0, NaN
    end
    binding = 0
    max_loading = 0.0
    for b in values(data["branch"])
        Int(b["br_status"]) == 1 || continue
        id = string(Int(b["index"]))
        haskey(result["solution"]["branch"], id) || continue
        pf = abs(get(result["solution"]["branch"][id], "pf", NaN))
        rate = Float64(b["rate_a"])
        if isfinite(pf) && isfinite(rate) && rate > 0
            ratio = pf / rate
            max_loading = max(max_loading, ratio)
            ratio >= 1.0 - 1.0e-6 && (binding += 1)
        end
    end
    return binding, max_loading
end

registry = Dict{String,Any}[]
base_rows = Dict{String,Any}[]
single_rows = Dict{String,Any}[]
pair_rows = Dict{String,Any}[]
g1_rows = Dict{String,Any}[]

for (family, size_class) in FAMILIES
    for variant in ("BASE", "API_STRESS")
        rel = variant == "BASE" ? family * ".m" : joinpath("api", family * "__api.m")
        path = joinpath(REPO_ROOT, rel)
        instance_id = family * "__" * variant
        println("INSTANCE_START|", instance_id, "|", Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sssZ"))
        flush(stdout)

        row = Dict{String,Any}(
            "instance_id" => instance_id,
            "case_family" => family,
            "variant" => variant,
            "size_class" => size_class,
            "relative_path" => replace(rel, '\\' => '/'),
            "absolute_path" => path,
            "file_exists" => isfile(path),
        )
        if !isfile(path)
            row["G0_status"] = "G0_FAIL_PARSE"
            row["G0_reason"] = "FIXED_CASE_FILE_MISSING"
            push!(registry, row)
            continue
        end

        row["file_size_bytes"] = filesize(path)
        row["sha256"] = bytes2hex(sha256(read(path)))
        data = try
            PowerModels.parse_file(path)
        catch err
            row["G0_status"] = "G0_FAIL_PARSE"
            row["G0_reason"] = "PARSE_ERROR: " * sprint(showerror, err)
            push!(registry, row)
            continue
        end

        ids = active_branch_ids(data)
        active_branches = [b for b in values(data["branch"]) if Int(b["br_status"]) == 1]
        active_gens = [g for g in values(data["gen"]) if Int(g["gen_status"]) == 1]
        bad_limits = count(b -> !(isfinite(Float64(b["rate_a"])) && Float64(b["rate_a"]) > 0.0), active_branches)
        cost_identifiable = any(g -> haskey(g, "cost") && !isempty(g["cost"]), active_gens)
        base_mva = Float64(data["baseMVA"])
        row["matpower_version"] = get(data, "source_version", "UNKNOWN")
        row["source_type"] = get(data, "source_type", "UNKNOWN")
        row["baseMVA"] = base_mva
        row["bus_count"] = length(data["bus"])
        row["generator_count"] = length(data["gen"])
        row["load_count"] = length(data["load"])
        row["branch_count"] = length(data["branch"])
        row["source_in_service_branch_count"] = length(ids)
        row["source_out_of_service_branch_count"] = length(data["branch"]) - length(ids)
        row["binary_switch_variable_count"] = length(ids)
        row["positive_finite_limit_count"] = length(active_branches) - bad_limits
        row["missing_or_nonpositive_limit_count"] = bad_limits
        row["generator_cost_identifiable"] = cost_identifiable
        row["input_connected_components"] = component_count(data)
        row["network_topology_identifiable"] = true
        row["generator_load_data_identifiable"] = true
        row["branch_status_identifiable"] = true
        row["branch_thermal_limit_identifiable"] = bad_limits == 0
        row["switching_variable_engineering_meaning"] = true
        row["objective_identifiable"] = cost_identifiable
        row["power_balance_identifiable"] = true

        prereq_ok = isfinite(base_mva) && base_mva > 0 && !isempty(data["bus"]) && !isempty(active_gens) && length(ids) >= 5 && bad_limits == 0 && cost_identifiable
        if !prereq_ok
            if length(ids) < 5
                row["G0_status"] = "G0_FAIL_NO_DISCRETE_FRONTIER"
                row["G0_reason"] = "FEWER_THAN_5_SOURCE_IN_SERVICE_BRANCHES"
            elseif bad_limits > 0
                row["G0_status"] = "G0_FAIL_MISSING_LIMITS"
                row["G0_reason"] = "ACTIVE_BRANCH_LIMIT_MISSING_OR_NONPOSITIVE"
            else
                row["G0_status"] = "G0_FAIL_OTHER_SOURCE_IDENTIFIABILITY"
                row["G0_reason"] = "SOURCE_FIELDS_NOT_IDENTIFIABLE"
            end
            push!(registry, row)
            continue
        end

        build_t0 = time_ns()
        pm = try
            PowerModels.instantiate_model(deepcopy(data), PowerModels.DCPPowerModel, PowerModels.build_opf)
        catch err
            row["G0_status"] = "G0_FAIL_OTHER_SOURCE_IDENTIFIABILITY"
            row["G0_reason"] = "MODEL_BUILD_ERROR: " * sprint(showerror, err)
            push!(registry, row)
            continue
        end
        build_time = (time_ns() - build_t0) / 1.0e9
        base_result, base_e2e, base_feasible = solve_base!(pm)
        base_term = string(base_result["termination_status"])
        base_obj = base_feasible ? Float64(base_result["objective"]) : NaN
        row["baseline_termination_status"] = base_term
        row["baseline_feasible"] = base_feasible
        row["baseline_objective"] = base_obj
        row["baseline_model_build_time_seconds"] = build_time
        row["baseline_solver_time_seconds"] = get(base_result, "solve_time", NaN)
        row["baseline_warm_end_to_end_seconds"] = base_e2e
        if !base_feasible
            row["G0_status"] = "G0_FAIL_BASELINE_INFEASIBLE"
            row["G0_reason"] = "BASE_DC_OPF_NOT_OPTIMAL"
            push!(registry, row)
            continue
        end
        row["G0_status"] = "G0_PASS"
        row["G0_reason"] = "SOURCE_IDENTIFIABLE_AND_BASELINE_FEASIBLE"
        push!(registry, row)

        binding, max_loading = loading_metrics(data, base_result)
        push!(base_rows, Dict(
            "instance_id" => instance_id,
            "case_family" => family,
            "variant" => variant,
            "objective" => base_obj,
            "termination_status" => base_term,
            "binding_thermal_limit_count" => binding,
            "max_branch_loading_fraction" => max_loading,
            "generator_dispatch" => jsonish_dispatch(base_result),
            "model_build_time_seconds" => build_time,
            "solver_time_seconds" => get(base_result, "solve_time", NaN),
            "warm_end_to_end_seconds" => base_e2e,
            "all_source_active_branches_forced_on" => true,
        ))

        base_components = component_count(data)
        local_singles = Dict{String,Any}[]
        for branch_id in ids
            b = data["branch"][string(branch_id)]
            result, elapsed, feasible = solve_topology(data, Set([branch_id]))
            obj = feasible ? Float64(result["objective"]) : NaN
            improvement = feasible ? 100.0 * (base_obj - obj) / abs(base_obj) : NaN
            ncomp = component_count(data, Set([branch_id]))
            srow = Dict{String,Any}(
                "instance_id" => instance_id,
                "case_family" => family,
                "variant" => variant,
                "branch_id" => branch_id,
                "from_bus" => Int(b["f_bus"]),
                "to_bus" => Int(b["t_bus"]),
                "feasible" => feasible,
                "termination_status" => string(result["termination_status"]),
                "objective" => obj,
                "relative_objective_improvement_pct" => improvement,
                "beneficial" => feasible && improvement > 1.0e-9,
                "islanding_flag" => ncomp > base_components,
                "island_count" => ncomp,
                "solver_time_seconds" => get(result, "solve_time", NaN),
                "warm_end_to_end_seconds" => elapsed,
                "source_status_was_in_service" => true,
            )
            push!(single_rows, srow)
            push!(local_singles, srow)
        end

        feasible_singles = filter(r -> r["feasible"], local_singles)
        sort!(feasible_singles, by=r -> (-Float64(r["relative_objective_improvement_pct"]), Int(r["branch_id"])))
        candidates = feasible_singles[1:min(20, length(feasible_singles))]
        local_pairs = Dict{String,Any}[]
        for ia in 1:length(candidates)-1
            for ib in ia+1:length(candidates)
                a, b = candidates[ia], candidates[ib]
                aid, bid = Int(a["branch_id"]), Int(b["branch_id"])
                result, elapsed, feasible = solve_topology(data, Set([aid, bid]))
                obj = feasible ? Float64(result["objective"]) : NaN
                improvement = feasible ? 100.0 * (base_obj - obj) / abs(base_obj) : NaN
                best_constituent = max(Float64(a["relative_objective_improvement_pct"]), Float64(b["relative_objective_improvement_pct"]))
                synergy = feasible ? improvement - best_constituent : NaN
                ncomp = component_count(data, Set([aid, bid]))
                prow = Dict{String,Any}(
                    "instance_id" => instance_id,
                    "case_family" => family,
                    "variant" => variant,
                    "branch_a" => aid,
                    "branch_b" => bid,
                    "single_a_improvement_pct" => a["relative_objective_improvement_pct"],
                    "single_b_improvement_pct" => b["relative_objective_improvement_pct"],
                    "feasible" => feasible,
                    "termination_status" => string(result["termination_status"]),
                    "objective" => obj,
                    "pair_improvement_pct" => improvement,
                    "synergy_over_best_constituent_percentage_points" => synergy,
                    "distinct_switch_actions" => aid != bid,
                    "islanding_flag" => ncomp > base_components,
                    "island_count" => ncomp,
                    "solver_time_seconds" => get(result, "solve_time", NaN),
                    "warm_end_to_end_seconds" => elapsed,
                    "candidate_selection_rank_a" => ia,
                    "candidate_selection_rank_b" => ib,
                    "selected_only_from_single_scan" => true,
                )
                push!(pair_rows, prow)
                push!(local_pairs, prow)
            end
        end

        beneficial = filter(r -> r["beneficial"], local_singles)
        feasible_pairs = filter(r -> r["feasible"], local_pairs)
        best_single = isempty(feasible_singles) ? NaN : maximum(Float64(r["relative_objective_improvement_pct"]) for r in feasible_singles)
        best_pair = isempty(feasible_pairs) ? NaN : maximum(Float64(r["pair_improvement_pct"]) for r in feasible_pairs)
        best_synergy = isempty(feasible_pairs) ? NaN : maximum(Float64(r["synergy_over_best_constituent_percentage_points"]) for r in feasible_pairs)
        pair_synergy_signal = !isempty(feasible_pairs) && best_synergy >= 0.10 - 1.0e-10
        g1_signal = length(beneficial) >= 2 && !isempty(feasible_pairs) && best_pair - best_single >= 0.10 - 1.0e-10
        beneficial_ids = join(sort(collect(Int(r["branch_id"]) for r in beneficial)), ";")
        top_candidate_ids = join((Int(r["branch_id"]) for r in candidates), ";")
        push!(g1_rows, Dict(
            "instance_id" => instance_id,
            "case_family" => family,
            "variant" => variant,
            "size_class" => size_class,
            "single_switch_scan_expected_count" => length(ids),
            "single_switch_scan_observed_count" => length(local_singles),
            "single_switch_scan_complete" => length(local_singles) == length(ids),
            "feasible_single_switch_count" => length(feasible_singles),
            "beneficial_single_switch_count" => length(beneficial),
            "beneficial_branch_ids" => beneficial_ids,
            "top20_candidate_branch_ids" => top_candidate_ids,
            "pair_scan_expected_count" => length(candidates) * (length(candidates) - 1) ÷ 2,
            "pair_scan_observed_count" => length(local_pairs),
            "pair_scan_complete" => length(local_pairs) == length(candidates) * (length(candidates) - 1) ÷ 2,
            "best_single_improvement_pct" => best_single,
            "best_pair_improvement_pct" => best_pair,
            "best_pair_synergy_over_constituents_pp" => best_synergy,
            "best_pair_minus_global_best_single_pp" => isempty(feasible_pairs) ? NaN : best_pair - best_single,
            "pair_synergy_threshold_pp" => 0.10,
            "pair_synergy_instance" => pair_synergy_signal,
            "G1_instance_signal" => g1_signal,
            "all_lines_on_locally_optimal_under_single_scan" => length(beneficial) == 0,
        ))
        println("INSTANCE_DONE|", instance_id, "|beneficial=", length(beneficial), "|best_single=", best_single, "|best_pair=", best_pair, "|g1=", g1_signal)
        flush(stdout)
    end
end

registry_headers = ["instance_id","case_family","variant","size_class","relative_path","absolute_path","file_exists","file_size_bytes","sha256","matpower_version","source_type","baseMVA","bus_count","generator_count","load_count","branch_count","source_in_service_branch_count","source_out_of_service_branch_count","binary_switch_variable_count","positive_finite_limit_count","missing_or_nonpositive_limit_count","generator_cost_identifiable","input_connected_components","network_topology_identifiable","generator_load_data_identifiable","branch_status_identifiable","branch_thermal_limit_identifiable","switching_variable_engineering_meaning","objective_identifiable","power_balance_identifiable","baseline_termination_status","baseline_feasible","baseline_objective","baseline_model_build_time_seconds","baseline_solver_time_seconds","baseline_warm_end_to_end_seconds","G0_status","G0_reason"]
base_headers = ["instance_id","case_family","variant","objective","termination_status","binding_thermal_limit_count","max_branch_loading_fraction","generator_dispatch","model_build_time_seconds","solver_time_seconds","warm_end_to_end_seconds","all_source_active_branches_forced_on"]
single_headers = ["instance_id","case_family","variant","branch_id","from_bus","to_bus","feasible","termination_status","objective","relative_objective_improvement_pct","beneficial","islanding_flag","island_count","solver_time_seconds","warm_end_to_end_seconds","source_status_was_in_service"]
pair_headers = ["instance_id","case_family","variant","branch_a","branch_b","single_a_improvement_pct","single_b_improvement_pct","feasible","termination_status","objective","pair_improvement_pct","synergy_over_best_constituent_percentage_points","distinct_switch_actions","islanding_flag","island_count","solver_time_seconds","warm_end_to_end_seconds","candidate_selection_rank_a","candidate_selection_rank_b","selected_only_from_single_scan"]
g1_headers = ["instance_id","case_family","variant","size_class","single_switch_scan_expected_count","single_switch_scan_observed_count","single_switch_scan_complete","feasible_single_switch_count","beneficial_single_switch_count","beneficial_branch_ids","top20_candidate_branch_ids","pair_scan_expected_count","pair_scan_observed_count","pair_scan_complete","best_single_improvement_pct","best_pair_improvement_pct","best_pair_synergy_over_constituents_pp","best_pair_minus_global_best_single_pp","pair_synergy_threshold_pp","pair_synergy_instance","G1_instance_signal","all_lines_on_locally_optimal_under_single_scan"]

write_csv(joinpath(RESULTS_ROOT, "PGLIB_CASE_REGISTRY.csv"), registry_headers, registry)
write_csv(joinpath(RESULTS_ROOT, "BASE_DC_OPF_RESULTS.csv"), base_headers, base_rows)
write_csv(joinpath(RAW_RESULTS, "SINGLE_SWITCH_SCAN.csv"), single_headers, single_rows)
write_csv(joinpath(RAW_RESULTS, "PAIR_SWITCH_SCAN.csv"), pair_headers, pair_rows)
write_csv(joinpath(RESULTS_ROOT, "G1_NONDEGENERACY_AUDIT.csv"), g1_headers, g1_rows)
println("COMPLETE|registry=", length(registry), "|single=", length(single_rows), "|pair=", length(pair_rows), "|g1=", length(g1_rows))
