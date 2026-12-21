# MIPVerify.jl (Tjeng, Xiao & Tedrake, ICLR 2019), used as is: the relaxed-input
# reference for ReLU networks. Called by scripts/mipverify_bridge.py, which writes
# the job and checks every answer; not meant to be run by hand.
#
#   julia --project=external/mipverify_env scripts/mipverify_runner.jl job.json out.json
#
# Query: the closest x in [0,1]^n (continuous, unweighted L1) that the network
# classifies as `target`, or as anything but `pred` when target is null.
# The bridge starts one process per point (so it can enforce a total wall-time
# cap); a tiny warm-up network absorbs JIT compilation first.

using MIPVerify, JuMP, Gurobi, NPZ, JSON
const MOI = JuMP.MOI

job = JSON.parsefile(ARGS[1])
outpath = ARGS[2]

z = npzread(job["weights"])
nL = count(k -> startswith(k, "W"), keys(z))
layers = MIPVerify.Layer[]
for i in 0:nL-1
    W = Float64.(z["W$i"]); b = Float64.(vec(z["b$i"]))
    if i == nL - 1 && size(W, 2) == 1
        # one binary logit -> two scores (0, logit): class 1 iff logit > 0
        W = hcat(zeros(size(W, 1)), W); b = [0.0, b[1]]
    end
    push!(layers, MIPVerify.Linear(W, b))
    i < nL - 1 && push!(layers, MIPVerify.ReLU())
end
nn = MIPVerify.Sequential(layers, job["model_id"])

const ENV_GRB = Gurobi.Env()
optimizer = () -> Gurobi.Optimizer(ENV_GRB)
tl = Float64(job["time_limit"])
main_opts = Dict("OutputFlag" => 0, "Threads" => 1, "TimeLimit" => tl, "Seed" => 0,
                 "IntFeasTol" => 1e-9, "FeasibilityTol" => Float64(get(job, "feasibility_tol", 1e-9)))
tight_opts = Dict("OutputFlag" => 0, "Threads" => 1,
                  "TimeLimit" => Float64(job["tightening_time_limit"]))
alg = Dict("interval_arithmetic" => MIPVerify.interval_arithmetic, "lp" => MIPVerify.lp,
           "mip" => MIPVerify.mip, "target_lp" => MIPVerify.target_lp)[job["tightening"]]
MIPVerify.set_log_level!("warn")

function solve_point(p)
    x = Float64.(p["x"])
    targeted = p["target"] !== nothing
    sel = targeted ? Int(p["target"]) + 1 : Int(p["pred"]) + 1       # 1-based
    t0 = time()
    d = find_adversarial_example(nn, x, sel, optimizer, main_opts;
        invert_target_selection = !targeted, pp = MIPVerify.UnrestrictedPerturbationFamily(),
        norm_order = 1, tightening_algorithm = alg, tightening_options = tight_opts,
        margin = Float64(job["margin"]))
    wall = time() - t0
    r = Dict{String,Any}("idx" => p["idx"], "wall_s" => wall,
                         "solve_status" => string(get(d, :SolveStatus, "none")))
    if haskey(d, :Model)
        m = d[:Model]
        r["solve_s"] = try solve_time(m) catch; nothing end
        r["node_count"] = try MOI.get(m, MOI.NodeCount()) catch; nothing end
        r["objective_bound"] = try objective_bound(m) catch; nothing end
        r["n_binary_vars"] = num_constraints(m, VariableRef, MOI.ZeroOne)
        if primal_status(m) == MOI.FEASIBLE_POINT
            r["distance"] = objective_value(m)
            r["witness"] = vec(value.(d[:PerturbedInput]))
        end
    end
    return r
end

points = job["points"]
results = Any[]
if !isempty(points)
    # JIT warm-up on a tiny network with the same layer types and input size,
    # so compilation is not charged to the first point (and no real point is
    # solved twice: one hard point can take longer than the per-point cap).
    n_in = length(points[1]["x"])
    tiny = MIPVerify.Sequential([MIPVerify.Linear(fill(0.01, n_in, 2), [0.0, 0.1]),
                                 MIPVerify.ReLU(),
                                 MIPVerify.Linear([1.0 -1.0; -1.0 1.0], [0.0, 0.0])],
                                "warmup")
    find_adversarial_example(tiny, fill(0.5, n_in), 1, optimizer, main_opts;
        invert_target_selection = true, pp = MIPVerify.UnrestrictedPerturbationFamily(),
        norm_order = 1, tightening_algorithm = alg, tightening_options = tight_opts,
        margin = Float64(job["margin"]))
end
# The bridge tells a point that used up its budget from a process that never
# got as far as starting it.
touch(outpath * ".started")
for p in points
    push!(results, solve_point(p))
    open(outpath, "w") do io
        JSON.print(io, Dict("results" => results))
    end
    println("  idx=$(p["idx"]) $(results[end]["solve_status"]) ",
            "d=$(get(results[end], "distance", nothing)) wall=$(round(results[end]["wall_s"], digits=2))s")
    flush(stdout)
end
