import torch
import torch.nn as nn

class BidirectionalLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers=2):
        super(BidirectionalLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # LSTM with dropout and bidirectional support
        self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers, 
                            batch_first=True, dropout=0.5, bidirectional=True)
        
        self.dropout = nn.Dropout(0.5)
        
        # Linear layer input is hidden_dim * 2 because of bidirectionality
        self.fc = nn.Linear(hidden_dim * 2, 1)
        
    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        
        # out: [batch, seq_len, hidden_dim*2]
        # hidden: [n_layers*2, batch, hidden_dim]
        out, (hidden, cell) = self.lstm(embedded)
        
        # Concatenate the final forward and backward hidden states
        cat_hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        
        return self.fc(self.dropout(cat_hidden))