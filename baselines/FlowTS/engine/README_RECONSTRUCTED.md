# `engine/` — RECONSTRUCTED, NOT FROM THE FLOWTS AUTHORS

`main.py` imports `engine.logger.Logger` and `engine.solver.Trainer`, but the
`engine/` package is absent from the official FlowTS/FM-TS GitHub repository
(UNITES-Lab/FMTS, `main` branch). Its README says "We will release all the
experiments code in a week" — that release never included this package, so
`python main.py --train` cannot run on the repo as published.

FM-TS is a fork of Diffusion-TS (Y-debug-sys/Diffusion-TS), whose `Trainer` exposes
exactly the API `main.py` calls: `Trainer(config, args, model, dataloader, logger)`,
`.train()`, `.load(milestone)`, `.sample(num, size_every, shape)`, `.restore(...)`.
These files are therefore taken from Diffusion-TS:

  logger.py   verbatim
  lr_sch.py   verbatim
  solver.py   verbatim EXCEPT three call sites, each tagged `# ADAPTED`, where
              FM_TS's method signatures differ from Diffusion-TS's model:

    1. train():  `self.model(data, target=data)`  ->  `self.model(data)`
       FM_TS.forward(self, x) accepts no `target` kwarg.
    2. sample(): dropped `model_kwargs` / `cond_fn`
       FM_TS.generate_mts(self, batch_size=16) accepts neither.
    3. restore(): `sample_infill(...)` / `fast_sample_infill(..., model_kwargs,
       sampling_steps)`  ->  `fast_sample_infill(shape, target, partial_mask)`
       FM_TS defines only the three-argument form.
    4. __init__(): `self.device = self.model.betas.device`  ->
       `next(self.model.parameters()).device`
       `betas` is Diffusion-TS's noise-schedule buffer; rectified flow has no noise
       schedule, so FM_TS has no such attribute.

    5. __init__(): `Path(config['solver']['results_folder'] + f'_{seq_length}')`  ->
       config key when present, else `args.save_dir` (i.e. the `results_folder`
       environment variable) used verbatim.
       FM-TS commented `results_folder` out of every Config/*.yaml and passes the
       folder via that env var, which main.py reads into args.save_dir and uses for
       its sample dumps. Checkpoints, samples and figures therefore share one folder.
    6. __init__(): `start_lr = config['solver'].get('base_lr', 1e-4)`  ->
       `float(os.environ.get('hucfg_lr', config['solver'].get('base_lr', 1e-4)))`
       run.sh exports `hucfg_lr` and NO surviving .py file reads it, so the missing
       solver did. Its comment there reads "## default 1e-3"; with the env var unset
       this falls back to the config's base_lr (1e-5 for stocks), so SET hucfg_lr
       EXPLICITLY if you care about matching their runs.
    7. __init__(): solver.scheduler is now optional (self.sch = None when absent) and
       the `self.sch.step(total_loss)` call in train() is guarded.
       No Config/*.yaml in FM-TS defines solver.scheduler, so the Diffusion-TS code
       would KeyError on every dataset. With it absent the LR stays constant.

VERIFIED: Trainer construction, config-key resolution, optimiser and EMA setup were
executed against Config/stocks.yaml. All four solver-required keys (ema,
gradient_accumulate_every, max_epochs, save_cycle) are present in all 14 configs.
The forward pass could not be exercised off-GPU: transformer.py hardcodes
`self.freqs_cis.cuda()` and FM_TS.sample() calls `.cuda()`, so this repo requires a
GPU regardless of these files.

KNOWN REMAINING GAP: forward_sample() calls `self.model.q_sample(...)`, which FM_TS
does not define. It is reached only from train_classfier(), and main.py has no code
path to it, so it cannot fire in normal train / sample / restore use. Left as-is
rather than guessed at.

Every model attribute the solver touches on the reachable paths (__init__, train,
sample, load, save, restore) was checked against FM_TS and resolves.

The optimiser (Adam), EMA, ReduceLROnPlateau schedule, gradient accumulation,
gradient clipping at 1.0, and checkpoint cadence are Diffusion-TS's, unmodified.
The flow-matching objective and sampler are untouched: they live entirely in
Models/interpretable_diffusion/FMTS.py, which is the authors' code.

CAVEAT: this reproduces the training procedure FM-TS inherits from its parent, not
necessarily the one the FM-TS authors ran. Numbers from it should not be reported as
reproductions of the FM-TS paper without checking against the authors directly.
