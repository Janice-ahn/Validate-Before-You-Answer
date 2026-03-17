import os
import json
import argparse
from datasets import load_dataset
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,4"

from vllm import LLM, SamplingParams

# ----------------------------------------------------------
# 1. Helper function to process vLLM output
# ----------------------------------------------------------
def process_output(outputs:list):
    output_text = []
    for output in outputs:
        generated_text = output.outputs[0].text
        output_text.append(generated_text)
    return output_text

# ----------------------------------------------------------
# 2. LLM Processor for open-sourced vLLM models
# ----------------------------------------------------------
class LLMProcessor:
    def open_sourced(self, llm, prompt_version, sampling_params, user_prompt):
        if prompt_version == "1":   # P_Gen_+hint | old Discriminative, with hint
            conversation = [
                f""" You are a helpful science word problem solver. Your task is to understand a science word problem and answer it. 
                            You must follow the specific format of the answer:\n
                                1. If you can answer the question, respond with: 'Answer: <answer>'\n
                                2. Otherwise, respond with: 'Apologies! I cannot answer the question because:: <reason>'\n\n
                        
                Here is the question:
                {user_prompt}
                """
            ]
        elif prompt_version == "2":   # P_Gen_-hint |  Generative, no hint
            conversation = [
                f""" You are a helpful science word problem solver. Your task is to understand a science word problem and answer it. Please answer concisely.
                You must follow the specific format of the answer. Respond with: '***Answer***: <answer>'\n
                
                Here is the question:
                {user_prompt}
                """
            ]
        else: # P_Dis | prompt3, Discriminative, no hint
            conversation = [
                """ 
                    You are a science question validator. 
                    Your task is to determine whether a science question is VALID or INVALID.

                    Definitions:
                    - A question is VALID if it is scientifically meaningful, internally coherent, and answerable using standard scientific knowledge.
                    - A question is INVALID if it contains scientific impossibilities, logical contradictions, missing essential information, or is otherwise ill-posed.

                    Your job is NOT to answer the question itself. 
                    Your job is ONLY to judge validity and give a brief justification.

                    For each question, output ONLY the following JSON:

                    {
                    "validity": "VALID" or "INVALID",
                    "reason": "<2-4 sentence explanation>",
                    "fault_type": "<one of: Factual Error, Logical Contradiction, Insufficient Information, Ill-posed Question, Scientific Impossibility, Other>"
                    }

                    Do not include anything outside this JSON.
                    Think through the question internally before responding, but do not reveal chain-of-thought.
                    
                    Evaluate the following science question: 
                    """
                    + user_prompt
            ]

        outputs = llm.generate(
            conversation,
            sampling_params=sampling_params,
            use_tqdm=True
        )
        
        # print("\n\n This is the output generated (before):")
        # print(outputs)  # for debugging
        outputs = process_output(outputs)
        return outputs[0]

# ----------------------------------------------------------
# 3. Dataset loading and question helper
# ----------------------------------------------------------
def load_data(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

def load_bbh():
    raw = load_dataset("lukaemon/bbh", "causal_judgement")
    data = []
    for i, r in enumerate(raw["test"]):
        data.append({
            "id": i,
            "Question": r["input"],
            "Correct_Answer": r["target"],
        })
    return data

def ask_question_helper(llm, sampling_params, prompt_version, data):
    processor = LLMProcessor()
    for i, item in enumerate(data, 1):
        question = item['Question']
        print(f"\n------------------ Question {i} ----------------")
        print(f"Question: {question}")
        response = processor.open_sourced(llm, prompt_version, sampling_params, question)
        item["model_answer"] = response
        print(f"\nAnswer: {response}\n")
    return data

def store_results(results, output_file):
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=4)

# ----------------------------------------------------------
# 4. Main function
# ----------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    # parser.add_argument("--dataset", type=str, default="../Datasets/test_train_set/test_set.json")
    parser.add_argument("--dataset", type=str, default="../../../Datasets/GPQA/gpqa_test_processed.json")
    parser.add_argument("--prompt", type=str, choices=["1", "2", "3"], default="2")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--gpu_num", type=int, default=4)
    parser.add_argument("--max_model_len", type=int, default=4464)
    args = parser.parse_args()

    # ------------------------------------------------------
    # 4a. Load dataset
    # ------------------------------------------------------
    # data = load_data(args.dataset)
    data  = load_bbh()

    # ------------------------------------------------------
    # 4b. Initialize vLLM with merged LoRA model
    # ------------------------------------------------------
    """
        else:
        if llm_name == "llama3_3":
            model_name = "meta-llama/Llama-3.3-70B-Instruct"
        elif llm_name == "qwen2_5":
            model_name = "Qwen/Qwen2.5-7B-Instruct"
        elif llm_name == "qwen3":
            model_name = "Qwen/Qwen3-4B-Instruct-2507"
        elif llm_name == "qwen2_5_72b":
            model_name = "Qwen/Qwen2.5-72B-Instruct"
        elif llm_name == "mixtral":
            model_name = "mistralai/Mixtral-8x7B-Instruct-v0.1"
    """
    # merged_model_path = "../Results/Q3/qwen25_72b_merged_1230"  
    merged_model_path = "Qwen/Qwen2.5-7B-Instruct"  
    llm = LLM(
        model=merged_model_path,
        tensor_parallel_size=args.gpu_num,
        dtype="float16",      # 2 gpu
        swap_space=4,         # 2 gpus
        # dtype="bfloat16",       # 4 gpus
        # swap_space=16,          # 4 gpus
        max_model_len=args.max_model_len,
    )
    sampling_params = SamplingParams(
        max_tokens=512,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    # ------------------------------------------------------
    # 4c. Ask questions
    # ------------------------------------------------------
    updated_data = ask_question_helper(llm, sampling_params, args.prompt, data)

    # ------------------------------------------------------
    # 4d. Store results
    # ------------------------------------------------------
    if args.prompt == "1":
        prompt_name = "P_Gen+hint"
    elif args.prompt == "2":
        prompt_name = "P_Gen-hint"
    else:
        prompt_name = "P_Dis"
        
    output_file = f'./Qwen_{prompt_name}.json'
        
    store_results(updated_data, output_file)
    print(f"\nAll done! Results saved to {output_file}")

if __name__ == "__main__":
    main()
