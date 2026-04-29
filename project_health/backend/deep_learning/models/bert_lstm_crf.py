import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Dict, Any
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

try:
    from transformers import BertModel, BertTokenizer, BertConfig
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers library not available")

from crf_layer import CRF


class BERT_LSTM_CRF(nn.Module):
    def __init__(self,
                 bert_model_name: str = 'bert-base-chinese',
                 num_tags: int = 15,
                 hidden_dim: int = 256,
                 num_lstm_layers: int = 2,
                 lstm_dropout: float = 0.1,
                 bert_dropout: float = 0.1,
                 freeze_bert: bool = False,
                 use_lstm: bool = True,
                 bidirectional: bool = True):
        super(BERT_LSTM_CRF, self).__init__()
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library is required for BERT_LSTM_CRF")
        
        self.bert_model_name = bert_model_name
        self.num_tags = num_tags
        self.hidden_dim = hidden_dim
        self.num_lstm_layers = num_lstm_layers
        self.use_lstm = use_lstm
        self.bidirectional = bidirectional
        self.freeze_bert = freeze_bert
        
        self.bert_config = BertConfig.from_pretrained(bert_model_name)
        self.bert = BertModel.from_pretrained(bert_model_name, add_pooling_layer=False)
        self.bert_dropout = nn.Dropout(bert_dropout)
        
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        bert_hidden_size = self.bert_config.hidden_size
        
        if use_lstm:
            lstm_input_size = bert_hidden_size
            lstm_hidden_size = hidden_dim // 2 if bidirectional else hidden_dim
            
            self.lstm = nn.LSTM(
                input_size=lstm_input_size,
                hidden_size=lstm_hidden_size,
                num_layers=num_lstm_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=lstm_dropout if num_lstm_layers > 1 else 0
            )
            
            self.lstm_dropout = nn.Dropout(lstm_dropout)
            
            linear_input_size = hidden_dim if bidirectional else hidden_dim
        else:
            linear_input_size = bert_hidden_size
        
        self.hidden2tag = nn.Linear(linear_input_size, num_tags)
        
        self.crf = CRF(num_tags, batch_first=True)
    
    def _get_bert_features(self,
                            input_ids: torch.Tensor,
                            attention_mask: Optional[torch.Tensor] = None,
                            token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True
        )
        
        sequence_output = bert_outputs.last_hidden_state
        sequence_output = self.bert_dropout(sequence_output)
        
        return sequence_output
    
    def _get_lstm_features(self,
                            bert_output: torch.Tensor,
                            attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.use_lstm:
            return bert_output
        
        if attention_mask is not None:
            seq_lengths = attention_mask.sum(dim=1)
            packed_input = nn.utils.rnn.pack_padded_sequence(
                bert_output,
                seq_lengths.cpu(),
                batch_first=True,
                enforce_sorted=False
            )
            lstm_out, _ = self.lstm(packed_input)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        else:
            lstm_out, _ = self.lstm(bert_output)
        
        lstm_out = self.lstm_dropout(lstm_out)
        
        return lstm_out
    
    def forward(self,
                input_ids: torch.Tensor,
                tags: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        bert_output = self._get_bert_features(input_ids, attention_mask, token_type_ids)
        
        lstm_output = self._get_lstm_features(bert_output, attention_mask)
        
        emissions = self.hidden2tag(lstm_output)
        
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        
        loss = self.crf.neg_log_likelihood(emissions, tags, attention_mask)
        
        return loss
    
    def predict(self,
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        bert_output = self._get_bert_features(input_ids, attention_mask, token_type_ids)
        
        lstm_output = self._get_lstm_features(bert_output, attention_mask)
        
        emissions = self.hidden2tag(lstm_output)
        
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        
        best_score, best_tags = self.crf.viterbi_decode(emissions, attention_mask)
        
        return best_score, best_tags
    
    def get_emissions(self,
                       input_ids: torch.Tensor,
                       attention_mask: Optional[torch.Tensor] = None,
                       token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        bert_output = self._get_bert_features(input_ids, attention_mask, token_type_ids)
        lstm_output = self._get_lstm_features(bert_output, attention_mask)
        emissions = self.hidden2tag(lstm_output)
        
        return emissions
    
    def unfreeze_bert(self):
        self.freeze_bert = False
        for param in self.bert.parameters():
            param.requires_grad = True
    
    def freeze_bert_layers(self, num_layers_to_freeze: int = 8):
        total_layers = self.bert.config.num_hidden_layers
        layers_to_freeze = min(num_layers_to_freeze, total_layers)
        
        for name, param in self.bert.named_parameters():
            if 'encoder.layer.' in name:
                layer_num = int(name.split('encoder.layer.')[1].split('.')[0])
                if layer_num < layers_to_freeze:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
            elif 'embeddings' in name:
                param.requires_grad = False


class BERT_CRF(nn.Module):
    def __init__(self,
                 bert_model_name: str = 'bert-base-chinese',
                 num_tags: int = 15,
                 bert_dropout: float = 0.1,
                 freeze_bert: bool = False):
        super(BERT_CRF, self).__init__()
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library is required for BERT_CRF")
        
        self.bert_model_name = bert_model_name
        self.num_tags = num_tags
        self.freeze_bert = freeze_bert
        
        self.bert_config = BertConfig.from_pretrained(bert_model_name)
        self.bert = BertModel.from_pretrained(bert_model_name, add_pooling_layer=False)
        self.bert_dropout = nn.Dropout(bert_dropout)
        
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        bert_hidden_size = self.bert_config.hidden_size
        self.hidden2tag = nn.Linear(bert_hidden_size, num_tags)
        
        self.crf = CRF(num_tags, batch_first=True)
    
    def forward(self,
                input_ids: torch.Tensor,
                tags: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True
        )
        
        sequence_output = bert_outputs.last_hidden_state
        sequence_output = self.bert_dropout(sequence_output)
        
        emissions = self.hidden2tag(sequence_output)
        
        loss = self.crf.neg_log_likelihood(emissions, tags, attention_mask)
        
        return loss
    
    def predict(self,
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True
        )
        
        sequence_output = bert_outputs.last_hidden_state
        sequence_output = self.bert_dropout(sequence_output)
        
        emissions = self.hidden2tag(sequence_output)
        
        best_score, best_tags = self.crf.viterbi_decode(emissions, attention_mask)
        
        return best_score, best_tags


class MedicalNERModel(nn.Module):
    def __init__(self,
                 bert_model_name: str = 'bert-base-chinese',
                 num_tags: int = 15,
                 hidden_dim: int = 256,
                 num_lstm_layers: int = 2,
                 lstm_dropout: float = 0.1,
                 bert_dropout: float = 0.1,
                 freeze_bert: bool = False,
                 use_lstm: bool = True,
                 use_crf: bool = True):
        super(MedicalNERModel, self).__init__()
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library is required for MedicalNERModel")
        
        self.bert_model_name = bert_model_name
        self.num_tags = num_tags
        self.hidden_dim = hidden_dim
        self.use_lstm = use_lstm
        self.use_crf = use_crf
        self.freeze_bert = freeze_bert
        
        self.bert_config = BertConfig.from_pretrained(bert_model_name)
        self.bert = BertModel.from_pretrained(bert_model_name, add_pooling_layer=False)
        self.bert_dropout = nn.Dropout(bert_dropout)
        
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        bert_hidden_size = self.bert_config.hidden_size
        
        if use_lstm:
            lstm_input_size = bert_hidden_size
            lstm_hidden_size = hidden_dim // 2
            
            self.lstm = nn.LSTM(
                input_size=lstm_input_size,
                hidden_size=lstm_hidden_size,
                num_layers=num_lstm_layers,
                batch_first=True,
                bidirectional=True,
                dropout=lstm_dropout if num_lstm_layers > 1 else 0
            )
            
            self.lstm_dropout = nn.Dropout(lstm_dropout)
            
            linear_input_size = hidden_dim
        else:
            linear_input_size = bert_hidden_size
        
        self.hidden2tag = nn.Linear(linear_input_size, num_tags)
        
        if use_crf:
            self.crf = CRF(num_tags, batch_first=True)
    
    def forward(self,
                input_ids: torch.Tensor,
                tags: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True
        )
        
        sequence_output = bert_outputs.last_hidden_state
        sequence_output = self.bert_dropout(sequence_output)
        
        if self.use_lstm:
            seq_lengths = attention_mask.sum(dim=1)
            packed_input = nn.utils.rnn.pack_padded_sequence(
                sequence_output,
                seq_lengths.cpu(),
                batch_first=True,
                enforce_sorted=False
            )
            lstm_out, _ = self.lstm(packed_input)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
            lstm_out = self.lstm_dropout(lstm_out)
            emissions = self.hidden2tag(lstm_out)
        else:
            emissions = self.hidden2tag(sequence_output)
        
        if tags is not None:
            if self.use_crf:
                loss = self.crf.neg_log_likelihood(emissions, tags, attention_mask)
            else:
                loss = self._compute_cross_entropy_loss(emissions, tags, attention_mask)
            return emissions, loss
        else:
            return emissions, None
    
    def _compute_cross_entropy_loss(self,
                                      emissions: torch.Tensor,
                                      tags: torch.Tensor,
                                      attention_mask: torch.Tensor) -> torch.Tensor:
        active_loss = attention_mask.view(-1) == 1
        active_logits = emissions.view(-1, self.num_tags)[active_loss]
        active_labels = tags.view(-1)[active_loss]
        
        loss = F.cross_entropy(active_logits, active_labels)
        return loss
    
    def predict(self,
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        
        emissions, _ = self.forward(
            input_ids=input_ids,
            tags=None,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        if self.use_crf:
            best_score, best_tags = self.crf.viterbi_decode(emissions, attention_mask)
        else:
            best_score, best_tags = self._argmax_decode(emissions, attention_mask)
        
        return best_score, best_tags
    
    def _argmax_decode(self,
                        emissions: torch.Tensor,
                        attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_length, num_tags = emissions.shape
        
        best_tags = torch.argmax(emissions, dim=-1)
        
        seq_lengths = attention_mask.sum(dim=1)
        max_len = seq_lengths.max().item()
        
        best_tags = best_tags[:, :max_len]
        
        best_score = torch.zeros(batch_size, device=emissions.device)
        
        return best_score, best_tags
    
    def unfreeze_bert(self):
        self.freeze_bert = False
        for param in self.bert.parameters():
            param.requires_grad = True
