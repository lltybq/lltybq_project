import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple


class CRF(nn.Module):
    def __init__(self, num_tags: int, batch_first: bool = True):
        super(CRF, self).__init__()
        self.num_tags = num_tags
        self.batch_first = batch_first
        
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.transitions)
        nn.init.zeros_(self.start_transitions)
        nn.init.zeros_(self.end_transitions)
    
    def _forward_alg(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)
        
        seq_length, batch_size, num_tags = emissions.shape
        
        alpha = self.start_transitions + emissions[0]
        
        for i in range(1, seq_length):
            emit_score = emissions[i].unsqueeze(2)
            trans_score = self.transitions.unsqueeze(0)
            score = alpha.unsqueeze(1) + trans_score + emit_score
            
            alpha = torch.logsumexp(score, dim=2)
            
            alpha = torch.where(mask[i].unsqueeze(1), alpha, self._prev_alpha)
        
        alpha = alpha + self.end_transitions
        
        return torch.logsumexp(alpha, dim=1)
    
    def _score_sentence(self, emissions: torch.Tensor, tags: torch.Tensor, 
                        mask: torch.Tensor) -> torch.Tensor:
        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            tags = tags.transpose(0, 1)
            mask = mask.transpose(0, 1)
        
        seq_length, batch_size, num_tags = emissions.shape
        
        score = self.start_transitions[tags[0]]
        
        score += emissions[0, torch.arange(batch_size), tags[0]]
        
        for i in range(1, seq_length):
            score += self.transitions[tags[i-1], tags[i]] * mask[i]
            
            score += emissions[i, torch.arange(batch_size), tags[i]] * mask[i]
        
        seq_ends = mask.long().sum(dim=0) - 1
        last_tags = tags[seq_ends, torch.arange(batch_size)]
        score += self.end_transitions[last_tags]
        
        return score
    
    def neg_log_likelihood(self, emissions: torch.Tensor, tags: torch.Tensor,
                           mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(tags, dtype=torch.bool)
        
        forward_score = self._forward_alg(emissions, mask)
        gold_score = self._score_sentence(emissions, tags, mask)
        
        return torch.mean(forward_score - gold_score)
    
    def viterbi_decode(self, emissions: torch.Tensor, 
                       mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if mask is None:
            if self.batch_first:
                batch_size, seq_length, _ = emissions.shape
            else:
                seq_length, batch_size, _ = emissions.shape
            mask = torch.ones((batch_size, seq_length), dtype=torch.bool, device=emissions.device)
        
        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)
        
        seq_length, batch_size, num_tags = emissions.shape
        
        backpointers = []
        
        alpha = self.start_transitions + emissions[0]
        
        for i in range(1, seq_length):
            emit_score = emissions[i].unsqueeze(2)
            trans_score = self.transitions.unsqueeze(0)
            score = alpha.unsqueeze(1) + trans_score + emit_score
            
            max_score, best_tag = torch.max(score, dim=2)
            
            backpointers.append(best_tag)
            
            alpha = torch.where(mask[i].unsqueeze(1), max_score, alpha)
        
        alpha = alpha + self.end_transitions
        
        best_score, best_tag = torch.max(alpha, dim=1)
        
        best_paths = []
        best_tags_list = []
        
        seq_lengths = mask.long().sum(dim=0)
        
        for b in range(batch_size):
            seq_len = seq_lengths[b]
            if seq_len == 0:
                best_paths.append([])
                best_tags_list.append([])
                continue
            
            path = [best_tag[b].item()]
            
            if seq_len > 1:
                for i in range(len(backpointers) - 1, -1, -1):
                    if i < seq_len - 1:
                        best_tag_i = backpointers[i][b][path[-1]]
                        path.append(best_tag_i.item())
            
            path = path[::-1]
            best_paths.append(path)
            best_tags_list.append(torch.tensor(path, device=emissions.device))
        
        max_len = max(len(p) for p in best_tags_list) if best_tags_list else 0
        padded_tags = torch.full((batch_size, max_len), -1, 
                                  dtype=torch.long, device=emissions.device)
        
        for b in range(batch_size):
            if best_tags_list[b].numel() > 0:
                padded_tags[b, :len(best_tags_list[b])] = best_tags_list[b]
        
        return best_score, padded_tags


class BiLSTM_CRF(nn.Module):
    def __init__(self, 
                 vocab_size: int,
                 tag_to_ix: dict,
                 embedding_dim: int = 100,
                 hidden_dim: int = 256,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 bidirectional: bool = True):
        super(BiLSTM_CRF, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.tag_to_ix = tag_to_ix
        self.num_tags = len(tag_to_ix)
        self.bidirectional = bidirectional
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim // 2 if bidirectional else hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.dropout = nn.Dropout(dropout)
        
        lstm_output_dim = hidden_dim if bidirectional else hidden_dim
        self.hidden2tag = nn.Linear(lstm_output_dim, self.num_tags)
        
        self.crf = CRF(self.num_tags, batch_first=True)
    
    def _get_lstm_features(self, sentences: torch.Tensor, 
                           mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        embeds = self.embedding(sentences)
        embeds = self.dropout(embeds)
        
        lstm_out, _ = self.lstm(embeds)
        lstm_out = self.dropout(lstm_out)
        
        logits = self.hidden2tag(lstm_out)
        
        return logits
    
    def forward(self, sentences: torch.Tensor, tags: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        emissions = self._get_lstm_features(sentences, mask)
        
        if mask is None:
            mask = sentences != 0
        
        loss = self.crf.neg_log_likelihood(emissions, tags, mask)
        
        return loss
    
    def predict(self, sentences: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        emissions = self._get_lstm_features(sentences, mask)
        
        if mask is None:
            mask = sentences != 0
        
        best_score, best_tags = self.crf.viterbi_decode(emissions, mask)
        
        return best_score, best_tags


class LSTM_CRF_NER(nn.Module):
    def __init__(self,
                 num_tags: int,
                 embedding_dim: int = 100,
                 hidden_dim: int = 256,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 bidirectional: bool = True):
        super(LSTM_CRF_NER, self).__init__()
        
        self.num_tags = num_tags
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim // 2 if bidirectional else hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.dropout = nn.Dropout(dropout)
        
        lstm_output_dim = hidden_dim if bidirectional else hidden_dim
        self.hidden2tag = nn.Linear(lstm_output_dim, num_tags)
        
        self.crf = CRF(num_tags, batch_first=True)
    
    def forward(self, embeddings: torch.Tensor, tags: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        lstm_out, _ = self.lstm(embeddings)
        lstm_out = self.dropout(lstm_out)
        emissions = self.hidden2tag(lstm_out)
        
        if mask is None:
            mask = torch.ones((embeddings.size(0), embeddings.size(1)), 
                             dtype=torch.bool, device=embeddings.device)
        
        loss = self.crf.neg_log_likelihood(emissions, tags, mask)
        
        return loss
    
    def decode(self, embeddings: torch.Tensor,
               mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        lstm_out, _ = self.lstm(embeddings)
        lstm_out = self.dropout(lstm_out)
        emissions = self.hidden2tag(lstm_out)
        
        if mask is None:
            mask = torch.ones((embeddings.size(0), embeddings.size(1)), 
                             dtype=torch.bool, device=embeddings.device)
        
        best_score, best_tags = self.crf.viterbi_decode(emissions, mask)
        
        return best_score, best_tags
