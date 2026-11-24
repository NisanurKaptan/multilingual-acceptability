# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# ! This is a sample file for your experiments. You can change
# !     this file as you wish.
# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
from data_utils import Preprocessor, Dataset, Tokenizer
from trainer_utils import Trainer
from model import Model

import torch

features = ['language', 'sentence']
tokenizer = Tokenizer(pretrained_path="./saved_objects/tokenizer")
preprocessor = Preprocessor(feature_columns=features, label_column="label", tokenizer=tokenizer)

training_dataset = Dataset("./data/train.csv", preprocessor, batch_size=32, shuffle=True)
training_dataset = training_dataset.prepare_data()

validation_dataset = Dataset("./data/validation.csv", preprocessor, batch_size=32, shuffle=False)
validation_dataset = validation_dataset.prepare_data()

# test_dataset = Dataset("./data/test.csv", preprocessor, batch_size=32, shuffle=False)
# test_dataset = test_dataset.prepare_data()


model = Model(input_dim=tokenizer.vocab_size, output_dim=2, device="cuda", pretrained_path=None)
loss_fn   = None
optimizer = None

trainer = Trainer(model, optimizer, loss_fn, "test_model", device="cuda")
trainer.train(training_dataset, validation_dataset, epochs=100)

model.save("./saved_objects/model.pt")
