# Reference dev panels: oracle verification and Qwen4 tokenizer qualification

Tokenizer qualification is exact (no inference). `slot ok` counts realizations whose every candidate
answer has a canonical, prefix-consistent, terminator-consistent tokenization; issues are listed by name.

| panel | items | oracle checks | failures | tokenizers agree |
|---|---:|---:|---:|---:|
| bracket_closure-curve-dev | 240 | 1680 | 0 | 480/480 |
| bracket_closure-qual-dev | 96 | 672 | 0 | 192/192 |
| induction-curve-dev | 192 | 384 | 0 | 192/192 |
| induction-qual-dev | 48 | 96 | 0 | 48/48 |
| kv_lookup-budget-dev | 512 | 3072 | 0 | 3584/3584 |
| kv_lookup-overwrite-dev | 256 | 1536 | 0 | 1792/1792 |
| kv_lookup-qual-dev | 128 | 768 | 0 | 896/896 |
| kv_lookup-similar-dev | 320 | 1920 | 0 | 2240/2240 |
| list_state-aliasing-dev | 576 | 3456 | 0 | 4032/4032 |
| list_state-curve-dev | 480 | 2880 | 0 | 3360/3360 |
| list_state-qual-dev | 384 | 2304 | 0 | 2688/2688 |
| variable_tracing-curve-dev-v2 | 400 | 2400 | 0 | 2800/2800 |
| variable_tracing-distractors-dev-v2 | 400 | 2400 | 0 | 2800/2800 |
| variable_tracing-qual-dev-v2 | 160 | 960 | 0 | 1120/1120 |
| variable_tracing-reassignment-dev-v2 | 240 | 1440 | 0 | 1680/1680 |

| panel | condition (language/format/channel) | n | slot ok | slot classes | QSA regime | prompt tokens | issues |
|---|---|---:|---:|---|---|---|---|
| bracket_closure-curve-dev | javascript/plain/raw | 240 | 240 | first_char 240 | identity 240 | 5-69 | none |
| bracket_closure-curve-dev | python/plain/raw | 240 | 240 | first_char 240 | identity 240 | 4-68 | none |
| bracket_closure-qual-dev | javascript/plain/raw | 96 | 96 | first_char 96 | identity 96 | 5-21 | none |
| bracket_closure-qual-dev | python/plain/raw | 96 | 96 | first_char 96 | identity 96 | 4-20 | none |
| induction-curve-dev | text/plain/raw | 192 | 192 | single_token 192 | identity 192 | 12-73 | none |
| induction-qual-dev | text/plain/raw | 48 | 48 | single_token 48 | identity 48 | 12-12 | none |
| kv_lookup-budget-dev | javascript/chat/chat_cue_historical | 512 | 0 | single_token 512 | identity 256, sparse 256 | 444-5548 | noncanonical_answer_boundary 512, terminator_merges_with_answer 512 |
| kv_lookup-budget-dev | javascript/chat/chat_nothink | 512 | 512 | single_token 512 | identity 256, sparse 256 | 453-5557 | none |
| kv_lookup-budget-dev | javascript/comment/raw | 512 | 512 | single_token 512 | identity 256, sparse 256 | 407-5511 | none |
| kv_lookup-budget-dev | python/chat/chat_cue_historical | 512 | 0 | single_token 512 | identity 256, sparse 256 | 441-5545 | noncanonical_answer_boundary 512, terminator_merges_with_answer 512 |
| kv_lookup-budget-dev | python/chat/chat_nothink | 512 | 512 | single_token 512 | identity 256, sparse 256 | 450-5554 | none |
| kv_lookup-budget-dev | python/comment/raw | 512 | 512 | single_token 512 | identity 256, sparse 256 | 406-5510 | none |
| kv_lookup-budget-dev | python/doctest/raw | 512 | 512 | shared_prefix 512 | identity 256, sparse 256 | 450-6113 | none |
| kv_lookup-overwrite-dev | javascript/chat/chat_cue_historical | 256 | 0 | single_token 256 | identity 256 | 520-659 | noncanonical_answer_boundary 256, terminator_merges_with_answer 256 |
| kv_lookup-overwrite-dev | javascript/chat/chat_nothink | 256 | 256 | single_token 256 | identity 256 | 529-668 | none |
| kv_lookup-overwrite-dev | javascript/comment/raw | 256 | 256 | single_token 256 | identity 256 | 481-620 | none |
| kv_lookup-overwrite-dev | python/chat/chat_cue_historical | 256 | 0 | single_token 256 | identity 256 | 517-657 | noncanonical_answer_boundary 256, terminator_merges_with_answer 256 |
| kv_lookup-overwrite-dev | python/chat/chat_nothink | 256 | 256 | single_token 256 | identity 256 | 526-666 | none |
| kv_lookup-overwrite-dev | python/comment/raw | 256 | 256 | single_token 256 | identity 256 | 480-619 | none |
| kv_lookup-overwrite-dev | python/doctest/raw | 256 | 256 | shared_prefix 256 | identity 256 | 532-683 | none |
| kv_lookup-qual-dev | javascript/chat/chat_cue_historical | 128 | 0 | single_token 128 | identity 128 | 138-152 | noncanonical_answer_boundary 128, terminator_merges_with_answer 128 |
| kv_lookup-qual-dev | javascript/chat/chat_nothink | 128 | 128 | single_token 128 | identity 128 | 147-161 | none |
| kv_lookup-qual-dev | javascript/comment/raw | 128 | 128 | single_token 128 | identity 128 | 100-114 | none |
| kv_lookup-qual-dev | python/chat/chat_cue_historical | 128 | 0 | single_token 128 | identity 128 | 135-150 | noncanonical_answer_boundary 128, terminator_merges_with_answer 128 |
| kv_lookup-qual-dev | python/chat/chat_nothink | 128 | 128 | single_token 128 | identity 128 | 144-159 | none |
| kv_lookup-qual-dev | python/comment/raw | 128 | 128 | single_token 128 | identity 128 | 99-113 | none |
| kv_lookup-qual-dev | python/doctest/raw | 128 | 128 | shared_prefix 128 | identity 128 | 109-123 | none |
| kv_lookup-similar-dev | javascript/chat/chat_cue_historical | 320 | 0 | single_token 320 | identity 320 | 508-544 | noncanonical_answer_boundary 320, terminator_merges_with_answer 320 |
| kv_lookup-similar-dev | javascript/chat/chat_nothink | 320 | 320 | single_token 320 | identity 320 | 517-553 | none |
| kv_lookup-similar-dev | javascript/comment/raw | 320 | 320 | single_token 320 | identity 320 | 470-506 | none |
| kv_lookup-similar-dev | python/chat/chat_cue_historical | 320 | 0 | single_token 320 | identity 320 | 505-542 | noncanonical_answer_boundary 320, terminator_merges_with_answer 320 |
| kv_lookup-similar-dev | python/chat/chat_nothink | 320 | 320 | single_token 320 | identity 320 | 514-551 | none |
| kv_lookup-similar-dev | python/comment/raw | 320 | 320 | single_token 320 | identity 320 | 469-505 | none |
| kv_lookup-similar-dev | python/doctest/raw | 320 | 320 | shared_prefix 320 | identity 320 | 520-559 | none |
| list_state-aliasing-dev | javascript/chat/chat_cue_historical | 576 | 192 | single_token 576 | identity 576 | 119-179 | noncanonical_answer_boundary 384, terminator_merges_with_answer 384 |
| list_state-aliasing-dev | javascript/chat/chat_nothink | 576 | 576 | single_token 576 | identity 576 | 128-188 | none |
| list_state-aliasing-dev | javascript/comment/raw | 576 | 576 | single_token 576 | identity 576 | 82-141 | none |
| list_state-aliasing-dev | python/chat/chat_cue_historical | 576 | 192 | single_token 576 | identity 576 | 112-155 | noncanonical_answer_boundary 384, terminator_merges_with_answer 384 |
| list_state-aliasing-dev | python/chat/chat_nothink | 576 | 576 | single_token 576 | identity 576 | 121-164 | none |
| list_state-aliasing-dev | python/comment/raw | 576 | 576 | single_token 576 | identity 576 | 77-120 | none |
| list_state-aliasing-dev | python/doctest/raw | 576 | 576 | single_token 576 | identity 576 | 81-123 | none |
| list_state-curve-dev | javascript/chat/chat_cue_historical | 480 | 0 | single_token 480 | identity 480 | 96-275 | noncanonical_answer_boundary 480, terminator_merges_with_answer 480 |
| list_state-curve-dev | javascript/chat/chat_nothink | 480 | 480 | single_token 480 | identity 480 | 105-284 | none |
| list_state-curve-dev | javascript/comment/raw | 480 | 480 | single_token 480 | identity 480 | 59-238 | none |
| list_state-curve-dev | python/chat/chat_cue_historical | 480 | 0 | single_token 480 | identity 480 | 91-224 | noncanonical_answer_boundary 480, terminator_merges_with_answer 480 |
| list_state-curve-dev | python/chat/chat_nothink | 480 | 480 | single_token 480 | identity 480 | 100-233 | none |
| list_state-curve-dev | python/comment/raw | 480 | 480 | single_token 480 | identity 480 | 56-189 | none |
| list_state-curve-dev | python/doctest/raw | 480 | 480 | single_token 480 | identity 480 | 58-193 | none |
| list_state-qual-dev | javascript/chat/chat_cue_historical | 384 | 96 | single_token 384 | identity 384 | 86-117 | noncanonical_answer_boundary 288, terminator_merges_with_answer 288 |
| list_state-qual-dev | javascript/chat/chat_nothink | 384 | 384 | single_token 384 | identity 384 | 95-126 | none |
| list_state-qual-dev | javascript/comment/raw | 384 | 384 | single_token 384 | identity 384 | 49-80 | none |
| list_state-qual-dev | python/chat/chat_cue_historical | 384 | 96 | single_token 384 | identity 384 | 83-108 | noncanonical_answer_boundary 288, terminator_merges_with_answer 288 |
| list_state-qual-dev | python/chat/chat_nothink | 384 | 384 | single_token 384 | identity 384 | 92-117 | none |
| list_state-qual-dev | python/comment/raw | 384 | 384 | single_token 384 | identity 384 | 48-70 | none |
| list_state-qual-dev | python/doctest/raw | 384 | 384 | single_token 384 | identity 384 | 49-69 | none |
| variable_tracing-curve-dev-v2 | javascript/chat/chat_cue_historical | 400 | 400 | single_token 400 | identity 400 | 71-136 | none |
| variable_tracing-curve-dev-v2 | javascript/chat/chat_nothink | 400 | 400 | single_token 400 | identity 400 | 80-145 | none |
| variable_tracing-curve-dev-v2 | javascript/comment/raw | 400 | 400 | single_token 400 | identity 400 | 35-100 | none |
| variable_tracing-curve-dev-v2 | python/chat/chat_cue_historical | 400 | 400 | single_token 400 | identity 400 | 63-117 | none |
| variable_tracing-curve-dev-v2 | python/chat/chat_nothink | 400 | 400 | single_token 400 | identity 400 | 72-126 | none |
| variable_tracing-curve-dev-v2 | python/comment/raw | 400 | 400 | single_token 400 | identity 400 | 29-83 | none |
| variable_tracing-curve-dev-v2 | python/doctest/raw | 400 | 400 | single_token 400 | identity 400 | 30-91 | none |
| variable_tracing-distractors-dev-v2 | javascript/chat/chat_cue_historical | 400 | 400 | single_token 400 | identity 400 | 70-174 | none |
| variable_tracing-distractors-dev-v2 | javascript/chat/chat_nothink | 400 | 400 | single_token 400 | identity 400 | 79-183 | none |
| variable_tracing-distractors-dev-v2 | javascript/comment/raw | 400 | 400 | single_token 400 | identity 400 | 34-138 | none |
| variable_tracing-distractors-dev-v2 | python/chat/chat_cue_historical | 400 | 400 | single_token 400 | identity 400 | 62-146 | none |
| variable_tracing-distractors-dev-v2 | python/chat/chat_nothink | 400 | 400 | single_token 400 | identity 400 | 71-155 | none |
| variable_tracing-distractors-dev-v2 | python/comment/raw | 400 | 400 | single_token 400 | identity 400 | 28-112 | none |
| variable_tracing-distractors-dev-v2 | python/doctest/raw | 400 | 400 | single_token 400 | identity 400 | 29-125 | none |
| variable_tracing-qual-dev-v2 | javascript/chat/chat_cue_historical | 160 | 160 | single_token 160 | identity 160 | 59-72 | none |
| variable_tracing-qual-dev-v2 | javascript/chat/chat_nothink | 160 | 160 | single_token 160 | identity 160 | 68-81 | none |
| variable_tracing-qual-dev-v2 | javascript/comment/raw | 160 | 160 | single_token 160 | identity 160 | 23-34 | none |
| variable_tracing-qual-dev-v2 | python/chat/chat_cue_historical | 160 | 160 | single_token 160 | identity 160 | 53-65 | none |
| variable_tracing-qual-dev-v2 | python/chat/chat_nothink | 160 | 160 | single_token 160 | identity 160 | 62-74 | none |
| variable_tracing-qual-dev-v2 | python/comment/raw | 160 | 160 | single_token 160 | identity 160 | 19-28 | none |
| variable_tracing-qual-dev-v2 | python/doctest/raw | 160 | 160 | single_token 160 | identity 160 | 18-28 | none |
| variable_tracing-reassignment-dev-v2 | javascript/chat/chat_cue_historical | 240 | 240 | single_token 240 | identity 240 | 102-125 | none |
| variable_tracing-reassignment-dev-v2 | javascript/chat/chat_nothink | 240 | 240 | single_token 240 | identity 240 | 111-134 | none |
| variable_tracing-reassignment-dev-v2 | javascript/comment/raw | 240 | 240 | single_token 240 | identity 240 | 65-87 | none |
| variable_tracing-reassignment-dev-v2 | python/chat/chat_cue_historical | 240 | 240 | single_token 240 | identity 240 | 88-106 | none |
| variable_tracing-reassignment-dev-v2 | python/chat/chat_nothink | 240 | 240 | single_token 240 | identity 240 | 97-115 | none |
| variable_tracing-reassignment-dev-v2 | python/comment/raw | 240 | 240 | single_token 240 | identity 240 | 51-70 | none |
| variable_tracing-reassignment-dev-v2 | python/doctest/raw | 240 | 240 | single_token 240 | identity 240 | 57-76 | none |
