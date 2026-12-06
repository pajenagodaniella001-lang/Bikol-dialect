train_result = trainer.train()

print(train_result)

print("Global steps:", trainer.state.global_step)

print(
    "Best checkpoint:",
    trainer.state.best_model_checkpoint
)

print(
    "Best validation loss:",
    trainer.state.best_metric
)
