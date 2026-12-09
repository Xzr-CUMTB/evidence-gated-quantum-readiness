using PowerModels
using JuMP
using SCIP
using Dates
using Logging
using Printf

const MOI = JuMP.MOI
Logging.disable_logging(Logging.Info)
PowerModels.silence()

const ROOT = normpath(joinpath(@__DIR__, ".."))
const EXT_ROOT = ROOT
const REPO_ROOT = joinpath(ROOT, "inputs", "pglib")
const RAW_RESULTS = joinpath(EXT_ROOT, "results")
mkpath(RAW_RESULTS)

const FAMILIES = [
    ("pglib_opf_case14_ieee", "SMALL"),
    ("pglib_opf_case30_ieee", "SMALL"),
    ("pglib_opf_case57_ieee", "MEDIUM"),
    ("pglib_opf_case118_ieee", "MEDIUM"),
    ("pglib_opf_case300_ieee", "LARGE"),
    ("pglib_opf_case500_goc", "LARGE"),
]

function instances()
    rows = NamedTuple[]
    for (family, size_class) in FAMILIES
        for variant in ("BASE", "API_STRESS")
            rel = variant == "BASE" ? family * ".m" : joinpath("api", family * "__api.m")
            push!(rows, (instance_id=family * "__" * variant, family=family, variant=variant, size_class=size_class, path=joinpath(REPO_ROOT, rel)))
        end
    end
    return rows
end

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

function append_csv(path, headers, row; reset=false)
    mode = reset ? "w" : "a"
    open(path, mode) do io
        reset && println(io, join(headers, ","))
        println(io, join((csv_value(get(row, h, missing)) for h in headers), ","))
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

function topology_metrics(data, on_ids::Set{Int})
    buses = active_bus_ids(data)
    adjacent = Dict(i => Int[] for i in buses)
    for b in values(data["branch"])
        id = Int(b["index"])
        if Int(b["br_status"]) == 1 && id in on_ids
            f, t = Int(b["f_bus"]), Int(b["t_bus"])
            haskey(adjacent, f) && haskey(adjacent, t) || continue
            push!(adjacent[f], t)
            push!(adjacent[t], f)
        end
    end
    bus_load = Dict(i => 0.0 for i in buses)
    bus_gen = Dict(i => 0 for i in buses)
    for load in values(data["load"])
        Int(load["status"]) == 1 || continue
        b = Int(load["load_bus"])
        haskey(bus_load, b) && (bus_load[b] += abs(Float64(load["pd"])))
    end
    for gen in values(data["gen"])
        Int(gen["gen_status"]) == 1 || continue
        b = Int(gen["gen_bus"])
        haskey(bus_gen, b) && (bus_gen[b] += 1)
    end
    seen = Set{Int}()
    comps = Vector{Vector{Int}}()
    for start in buses
        start in seen && continue
        stack = [start]
        comp = Int[]
        push!(seen, start)
        while !isempty(stack)
            u = pop!(stack)
            push!(comp, u)
            for v in adjacent[u]
                if !(v in seen)
                    push!(seen, v)
                    push!(stack, v)
                end
            end
        end
        push!(comps, comp)
    end
    load_islands = count(c -> sum(bus_load[b] for b in c) > 1.0e-10, comps)
    gen_islands = count(c -> sum(bus_gen[b] for b in c) > 0, comps)
    return length(comps), load_islands, gen_islands
end

function status_has_value(result)
    return haskey(result, "objective") && result["objective"] isa Number && isfinite(Float64(result["objective"]))
end

function solve_dc_topology(data, off_ids::Set{Int})
    fixed_data = deepcopy(data)
    for id in off_ids
        fixed_data["branch"][string(id)]["br_status"] = 0
    end
    t0 = time_ns()
    result = with_logger(NullLogger()) do
        PowerModels.solve_dc_opf(fixed_data, optimizer_factory())
    end
    elapsed = (time_ns() - t0) / 1.0e9
    feasible = result["termination_status"] in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL, MOI.LOCALLY_SOLVED, MOI.ALMOST_LOCALLY_SOLVED) && status_has_value(result)
    return result, elapsed, feasible
end

function build_fixed_topology_scanner(data)
    pm = PowerModels.instantiate_model(deepcopy(data), PowerModels.DCPPowerModel, PowerModels.build_ots; ref_extensions=[PowerModels.ref_add_on_off_va_bounds!])
    z = PowerModels.var(pm, :z_branch)
    # PowerModels supplies starts for many variables. SCIP.jl re-submits these on
    # every optimize! call and eventually exhausts its solution store, so clear
    # starts once; this does not change the feasible region or objective.
    for v in JuMP.all_variables(pm.model)
        JuMP.set_start_value(v, nothing)
    end
    return pm, z
end

function solve_fixed_topology!(pm, z, off_ids::Set{Int}; first_solve=false)
    for id in axes(z, 1)
        JuMP.fix(z[id], id in off_ids ? 0.0 : 1.0; force=true)
    end
    t0 = time_ns()
    result = if first_solve
        with_logger(NullLogger()) do
            PowerModels.optimize_model!(pm; optimizer=optimizer_factory())
        end
    else
        with_logger(NullLogger()) do
            PowerModels.optimize_model!(pm)
        end
    end
    elapsed = (time_ns() - t0) / 1.0e9
    feasible = result["termination_status"] in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL, MOI.LOCALLY_SOLVED, MOI.ALMOST_LOCALLY_SOLVED) && status_has_value(result)
    return result, elapsed, feasible
end

function load_g1_best_singles(path)
    lines = readlines(path)
    header = split(lines[1], ',')
    idx = Dict(h => i for (i, h) in enumerate(header))
    best = Dict{String,NamedTuple}()
    for line in lines[2:end]
        cols = split(line, ',')
        cols[idx["feasible"]] == "true" || continue
        instance_id = cols[idx["instance_id"]]
        improvement = parse(Float64, cols[idx["relative_objective_improvement_pct"]])
        objective = parse(Float64, cols[idx["objective"]])
        branch_id = parse(Int, cols[idx["branch_id"]])
        if !haskey(best, instance_id) || improvement > best[instance_id].improvement + 1.0e-14 || (abs(improvement-best[instance_id].improvement) <= 1.0e-14 && branch_id < best[instance_id].branch_id)
            best[instance_id] = (branch_id=branch_id, improvement=improvement, objective=objective)
        end
    end
    return best
end

function load_baselines(path)
    lines = readlines(path)
    header = split(lines[1], ',')
    idx = Dict(h => i for (i, h) in enumerate(header))
    out = Dict{String,Float64}()
    for line in lines[2:end]
        cols = split(line, ',')
        out[cols[idx["instance_id"]]] = parse(Float64, cols[idx["objective"]])
    end
    return out
end

function run_greedy(all_instances)
    out = joinpath(RAW_RESULTS, "GREEDY_REUSABLE_RESULTS.csv")
    headers = ["instance_id","case_family","variant","size_class","initial_objective","final_objective","objective_improvement_pct","selected_sequence","objective_trajectory","number_switched","iterations","candidate_dc_opf_solves","runtime_seconds","stopped_no_strict_improvement","used_exact_solution_information","candidate_solve_implementation"]
    best_first = load_g1_best_singles(joinpath(RAW_RESULTS, "SINGLE_SWITCH_SCAN.csv"))
    baselines = load_baselines(joinpath(ROOT, "results", "BASE_DC_OPF_RESULTS.csv"))
    completed = Set{String}()
    if isfile(out)
        for line in readlines(out)[2:end]
            isempty(line) || push!(completed, split(line, ',')[1])
        end
    end
    first_write = !isfile(out)
    for inst in all_instances
        if inst.instance_id in completed
            println("GREEDY_RESUME_SKIP|", inst.instance_id)
            continue
        end
        data = PowerModels.parse_file(inst.path)
        ids = active_branch_ids(data)
        initial_obj = baselines[inst.instance_id]
        current_obj = initial_obj
        off_ids = Set{Int}()
        sequence = Int[]
        trajectory = [initial_obj]
        solve_count = 0
        numerical_errors = 0
        fallback_solves = 0
        t0 = time_ns()

        # Reuse the preregistered complete G1 single scan for the first step.
        if haskey(best_first, inst.instance_id) && best_first[inst.instance_id].improvement > 1.0e-9
            first = best_first[inst.instance_id]
            push!(off_ids, first.branch_id)
            push!(sequence, first.branch_id)
            current_obj = first.objective
            push!(trajectory, current_obj)
        end

        while !isempty(off_ids)
            # Rebuild once per accepted greedy step to prevent solver-state
            # accumulation across thousands of fixed-topology candidates.
            scanner, z = build_fixed_topology_scanner(data)
            scanner_first_solve = true
            best_id = nothing
            best_obj = current_obj
            for branch_id in ids
                branch_id in off_ids && continue
                trial = copy(off_ids)
                push!(trial, branch_id)
                result = nothing
                feasible = false
                try
                    result, _, feasible = solve_fixed_topology!(scanner, z, trial; first_solve=scanner_first_solve)
                    scanner_first_solve = false
                catch
                    numerical_errors += 1
                    fallback_solves += 1
                    try
                        result, _, feasible = solve_dc_topology(data, trial)
                    catch
                        result = nothing
                        feasible = false
                    end
                    scanner, z = build_fixed_topology_scanner(data)
                    scanner_first_solve = true
                end
                solve_count += 1
                feasible || continue
                obj = Float64(result["objective"])
                if obj < best_obj - max(1.0e-8, abs(current_obj) * 1.0e-10) || (abs(obj-best_obj) <= 1.0e-10 && best_id !== nothing && branch_id < best_id)
                    best_obj = obj
                    best_id = branch_id
                end
            end
            best_id === nothing && break
            push!(off_ids, best_id)
            push!(sequence, best_id)
            current_obj = best_obj
            push!(trajectory, current_obj)
        end
        elapsed = (time_ns() - t0) / 1.0e9
        row = Dict{String,Any}(
            "instance_id" => inst.instance_id,
            "case_family" => inst.family,
            "variant" => inst.variant,
            "size_class" => inst.size_class,
            "initial_objective" => initial_obj,
            "final_objective" => current_obj,
            "objective_improvement_pct" => 100.0 * (initial_obj-current_obj) / abs(initial_obj),
            "selected_sequence" => join(sequence, ";"),
            "objective_trajectory" => join((@sprintf("%.12g", x) for x in trajectory), ";"),
            "number_switched" => length(sequence),
            "iterations" => length(sequence),
            "candidate_dc_opf_solves" => solve_count,
            "runtime_seconds" => elapsed,
            "stopped_no_strict_improvement" => true,
            "used_exact_solution_information" => false,
            "candidate_solve_implementation" => "REUSABLE_POWERMODELS_BUILD_OTS_WITH_ALL_BRANCH_BINARIES_FIXED_PER_CANDIDATE;numerical_candidate_errors=$(numerical_errors);fresh_model_fallback_solves=$(fallback_solves)",
        )
        append_csv(out, headers, row; reset=first_write)
        first_write = false
        println("GREEDY_DONE|", inst.instance_id, "|switched=", length(sequence), "|solves=", solve_count, "|runtime=", elapsed)
        flush(stdout)
    end
end

function safe_model_attribute(model, attribute, default)
    try
        return MOI.get(JuMP.backend(model), attribute)
    catch
        return default
    end
end

function extract_on_ids(data, result)
    source_ids = Set(active_branch_ids(data))
    if !haskey(result, "solution") || !haskey(result["solution"], "branch")
        return Set{Int}()
    end
    on = Set{Int}()
    for id in source_ids
        s = get(result["solution"]["branch"], string(id), Dict{String,Any}())
        get(s, "br_status", 0.0) >= 0.5 && push!(on, id)
    end
    return on
end

function exact_once(data)
    build_t0 = time_ns()
    pm = PowerModels.instantiate_model(deepcopy(data), PowerModels.DCPPowerModel, PowerModels.build_ots; ref_extensions=[PowerModels.ref_add_on_off_va_bounds!])
    build_time = (time_ns() - build_t0) / 1.0e9
    solve_t0 = time_ns()
    result = with_logger(NullLogger()) do
        PowerModels.optimize_model!(pm; optimizer=optimizer_factory())
    end
    solve_wall = (time_ns() - solve_t0) / 1.0e9
    term = result["termination_status"]
    has_value = status_has_value(result)
    objective = has_value ? Float64(result["objective"]) : NaN
    bound = try Float64(JuMP.objective_bound(pm.model)) catch; get(result, "objective_lb", NaN) end
    gap = try Float64(JuMP.relative_gap(pm.model)) catch; NaN end
    nodes = safe_model_attribute(pm.model, MOI.NodeCount(), missing)
    simplex_iterations = safe_model_attribute(pm.model, MOI.SimplexIterations(), missing)
    on_ids = has_value ? extract_on_ids(data, result) : Set{Int}()
    comps, load_islands, gen_islands = has_value ? topology_metrics(data, on_ids) : (missing, missing, missing)
    return Dict{String,Any}(
        "termination_status" => string(term),
        "primal_status" => string(get(result, "primal_status", MOI.NO_SOLUTION)),
        "dual_status" => string(get(result, "dual_status", MOI.NO_SOLUTION)),
        "objective" => objective,
        "best_bound" => bound,
        "relative_mip_gap" => gap,
        "optimal_certificate" => term == MOI.OPTIMAL,
        "model_build_time_seconds" => build_time,
        "solver_reported_time_seconds" => get(result, "solve_time", NaN),
        "solve_wall_time_seconds" => solve_wall,
        "warm_end_to_end_seconds" => build_time + solve_wall,
        "node_count" => nodes,
        "simplex_iterations" => simplex_iterations,
        "source_active_branch_count" => length(active_branch_ids(data)),
        "branches_on" => length(on_ids),
        "branches_switched_off" => has_value ? length(active_branch_ids(data)) - length(on_ids) : missing,
        "switched_off_branch_ids" => has_value ? join(sort(collect(setdiff(Set(active_branch_ids(data)), on_ids))), ";") : "",
        "network_connected" => has_value ? comps == 1 : missing,
        "number_of_islands" => comps,
        "load_containing_islands" => load_islands,
        "generation_containing_islands" => gen_islands,
        "engineering_validity_warning" => has_value ? (comps > 1 && (load_islands > 1 || gen_islands > 1)) : missing,
    )
end

function run_exact(all_instances)
    out = joinpath(RAW_RESULTS, "S2_SOLVER_TIMING_RAW.csv")
    headers = ["instance_id","case_family","variant","size_class","repeat","solver","solver_version","threads","mip_gap_target","time_limit_seconds","termination_status","primal_status","dual_status","objective","best_bound","relative_mip_gap","optimal_certificate","model_build_time_seconds","solver_reported_time_seconds","solve_wall_time_seconds","warm_end_to_end_seconds","node_count","simplex_iterations","source_active_branch_count","branches_on","branches_switched_off","switched_off_branch_ids","network_connected","number_of_islands","load_containing_islands","generation_containing_islands","engineering_validity_warning","timing_excludes_compilation_clone_download"]

    # Unrecorded warm-up excludes package/JIT compilation from every gate timing.
    warm_data = PowerModels.parse_file(all_instances[1].path)
    warm = exact_once(warm_data)
    println("EXACT_WARMUP_DONE|", warm["termination_status"], "|", warm["warm_end_to_end_seconds"])
    flush(stdout)

    first_write = true
    for inst in all_instances
        data = PowerModels.parse_file(inst.path)
        for repeat in 1:5
            row = exact_once(data)
            row["instance_id"] = inst.instance_id
            row["case_family"] = inst.family
            row["variant"] = inst.variant
            row["size_class"] = inst.size_class
            row["repeat"] = repeat
            row["solver"] = "SCIP"
            row["solver_version"] = "10.0.3"
            row["threads"] = 1
            row["mip_gap_target"] = 1.0e-6
            row["time_limit_seconds"] = 300
            row["timing_excludes_compilation_clone_download"] = true
            append_csv(out, headers, row; reset=first_write)
            first_write = false
            println("EXACT_REPEAT_DONE|", inst.instance_id, "|", repeat, "|", row["termination_status"], "|e2e=", row["warm_end_to_end_seconds"], "|gap=", row["relative_mip_gap"])
            flush(stdout)
        end
    end
end

all_instances = instances()
run_greedy(all_instances)
run_exact(all_instances)
println("G2_RAW_COMPLETE|", Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sssZ"))
