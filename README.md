# DL- Developing a Deep Learning Model for NER using LSTM

## AIM
To develop an LSTM-based model for recognizing the named entities in the text.

## Problem Statement and Dataset


## DESIGN STEPS
STEP 1: Dataset Preparation
Load the Named Entity Recognition (NER) dataset containing words and their corresponding entity tags.
Separate the words and tags into sentences.
Split the dataset into training and testing sets.


STEP 2: Data Preprocessing
Create a vocabulary by assigning a unique index to each word.
Convert entity tags into numerical indices.
Apply padding to make all sentences have equal length.


STEP 3: Model Development
Define a BiLSTM (Bidirectional Long Short-Term Memory) model using PyTorch.
Add an embedding layer to convert words into dense vectors.
Use a bidirectional LSTM layer to learn contextual information from both directions.
Add a fully connected layer to predict entity tags.


STEP 4: Model Training
Define Cross Entropy Loss as the loss function.
Use the Adam optimizer with a learning rate of 0.001.
Train the model using forward propagation and backpropagation for 3 epochs.


STEP 5: Model Evaluation
Evaluate the trained model using the testing dataset.
Calculate training and validation losses.
Ignore padded words during loss calculation.


STEP 6: Prediction and Visualization
Predict named entities in sample text.
Display the predicted words with their corresponding entity tags.
Plot the training and validation loss against epochs to analyze model performance.

## PROGRAM

### Name:HARIPRASAD A
### Register Number:212225240048

```
# Model definition
class BiLSTMTagger(nn.Module):
    # Include your code here

# Model definition


    def __init__(self, vocab_size, tagset_size,
                 embedding_dim=64, hidden_dim=64):

        super(BiLSTMTagger, self).__init__()

        # Embedding layer
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=word2idx["ENDPAD"]
        )

        # Bidirectional LSTM layer
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        # Fully connected output layer
        self.fc = nn.Linear(hidden_dim * 2, tagset_size)

    def forward(self, input_ids):

        # Convert word indices into embeddings
        embedded = self.embedding(input_ids)

        # Pass embeddings through BiLSTM
        lstm_out, _ = self.lstm(embedded)

        # Generate tag predictions
        outputs = self.fc(lstm_out)

        return outputs
        


model = BiLSTMTagger(
    vocab_size=len(word2idx) + 1,
    tagset_size=len(tag2idx)
).to(device)


# Loss function
loss_fn = nn.CrossEntropyLoss()


# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001



def train_model(model, train_loader, test_loader, loss_fn, optimizer, epochs=3):
    # Include the training and evaluation functions

# Training and Evaluation Functions

    train_losses = []
    val_losses = []

    for epoch in range(epochs):

        # Training
        model.train()
        total_train_loss = 0

        for batch in train_loader:

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            # Forward propagation
            outputs = model(input_ids)

            # Ignore padded words during loss calculation
            mask = input_ids != word2idx["ENDPAD"]

            loss = loss_fn(
                outputs[mask],
                labels[mask]
            )

            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        total_val_loss = 0

        with torch.no_grad():

            for batch in test_loader:

                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids)

                mask = input_ids != word2idx["ENDPAD"]

                loss = loss_fn(
                    outputs[mask],
                    labels[mask]
                )

                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(test_loader)
        val_losses.append(avg_val_loss)

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Training Loss: {avg_train_loss:.4f} "
            f"Validation Loss: {avg_val_loss:.4f}"
        )

    return train_losses, val_losses 






  

model = 
loss_fn = 
optimizer = 


# Training and Evaluation Functions
def train_model(model, train_loader, test_loader, loss_fn, optimizer, epochs=3):
    # Include the training and evaluation functions



    return train_losses, val_losses


```

### OUTPUT
<img width="760" height="547" alt="image" src="https://github.com/user-attachments/assets/f0dcbd5f-36f0-473c-b548-5c0f78cb4c2f" />


### Sample Text Prediction
<img width="1001" height="493" alt="image" src="https://github.com/user-attachments/assets/a4aeb4c0-25dd-4687-a4c4-8740e442e825" />
## Loss Vs Epoch Plot


<img width="1073" height="305" alt="image" src="https://github.com/user-attachments/assets/3643da82-f1e2-49b0-99d2-b0f6d43f7a94" />


## RESULT
Thus, a 2-layer Recurrent Neural Network (RNN) model was successfully implemented and trained for 50 epochs using PyTorch to predict stock prices from historical closing data. Upon evaluation, the model effectively captured the overall price trend on the test dataset, achieving a final predicted closing price of 1107.80 against the actual closing price of 1115.65.
