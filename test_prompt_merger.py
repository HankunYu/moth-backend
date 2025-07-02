#!/usr/bin/env python3
"""
Prompt Merger Test Script
测试Ollama提示词融合功能的独立脚本
"""

import json
import re
import requests
import sys
from typing import Optional


class PromptMergerTester:
    """用于测试Ollama提示词融合功能的类"""
    
    def __init__(self, config_path: str = "config.json"):
        """初始化测试器"""
        self.config = self._load_config(config_path)
        
        # Ollama settings from config
        self.ollama_enabled = self.config["ollama"]["enabled"]
        self.ollama_host = self.config["ollama"]["host"]
        self.ollama_model = self.config["ollama"]["model"]
        self.ollama_timeout = self.config["ollama"]["timeout"]
        self.ollama_prompt_template = self.config["ollama"]["prompt_template"]
        
        print("🦋 Prompt Merger Tester 初始化完成")
        print(f"Ollama Host: {self.ollama_host}")
        print(f"Model: {self.ollama_model}")
        print(f"Enabled: {self.ollama_enabled}")
        print(f"Template: {self.ollama_prompt_template}")
        print("-" * 50)
    
    def _load_config(self, config_path: str) -> dict:
        """加载配置文件"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"❌ 配置文件未找到: {config_path}")
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"❌ 配置文件JSON格式错误: {e}")
            sys.exit(1)
    
    def _clean_prompt_content(self, prompt: str) -> str:
        """清理提示词内容，移除<think></think>标签"""
        # Remove <think></think> blocks (case insensitive, multiline)
        cleaned = re.sub(r'<think>.*?</think>', '', prompt, flags=re.IGNORECASE | re.DOTALL)
        # Clean up extra whitespace
        cleaned = ' '.join(cleaned.split())
        return cleaned.strip()
    
    def test_ollama_connection(self) -> bool:
        """测试Ollama连接"""
        try:
            print("🔍 测试Ollama连接...")
            
            # Test basic API connectivity
            response = requests.get(f"{self.ollama_host}/api/tags", timeout=5)
            if response.status_code != 200:
                print(f"❌ Ollama API未响应: {response.status_code}")
                return False
            
            # Check if specified model is available
            models = response.json().get("models", [])
            model_names = [model.get("name", "") for model in models]
            
            if self.ollama_model not in model_names:
                print(f"❌ 模型 '{self.ollama_model}' 未在Ollama中找到")
                print(f"可用模型: {model_names}")
                return False
            
            print("✅ Ollama连接测试成功")
            return True
            
        except requests.exceptions.Timeout:
            print("❌ Ollama连接超时")
            return False
        except requests.exceptions.ConnectionError:
            print(f"❌ 无法连接到Ollama: {self.ollama_host}")
            return False
        except Exception as e:
            print(f"❌ Ollama连接测试错误: {e}")
            return False
    
    def merge_prompts_with_ollama(self, prompt1: str, prompt2: str) -> str:
        """使用Ollama融合两个提示词"""
        if not self.ollama_enabled:
            # Fallback to simple concatenation if Ollama is disabled
            fallback_prompt = f"Offspring of: [{prompt1}] + [{prompt2}]"
            return self._clean_prompt_content(fallback_prompt)
        
        try:
            print(f"🤖 正在使用Ollama融合提示词...")
            print(f"输入1: {prompt1}")
            print(f"输入2: {prompt2}")
            
            # Format the prompt using the template
            merged_prompt_request = self.ollama_prompt_template.format(
                prompt1=prompt1, 
                prompt2=prompt2
            )
            
            print(f"🔧 融合请求: {merged_prompt_request}")
            
            # Prepare Ollama API request
            payload = {
                "model": self.ollama_model,
                "prompt": merged_prompt_request,
                "stream": False
            }
            
            # Send request to Ollama
            response = requests.post(
                f"{self.ollama_host}/api/generate",
                json=payload,
                timeout=self.ollama_timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                merged_prompt = result.get("response", "").strip()
                
                if merged_prompt:
                    # Remove <think></think> content from the merged prompt
                    cleaned_prompt = self._clean_prompt_content(merged_prompt)
                    print(f"✅ 融合成功: '{cleaned_prompt}'")
                    return cleaned_prompt
                else:
                    print("⚠️ Ollama返回空响应")
                    
            else:
                print(f"❌ Ollama API错误: {response.status_code} - {response.text}")
                
        except requests.exceptions.Timeout:
            print(f"❌ Ollama请求超时 ({self.ollama_timeout}秒)")
        except requests.exceptions.ConnectionError:
            print(f"❌ 无法连接到Ollama: {self.ollama_host}")
        except Exception as e:
            print(f"❌ 调用Ollama API时发生错误: {e}")
        
        # Fallback to simple concatenation if Ollama fails
        fallback_prompt = f"Offspring of: [{prompt1}] + [{prompt2}]"
        cleaned_fallback = self._clean_prompt_content(fallback_prompt)
        print(f"🔄 使用降级策略: {cleaned_fallback}")
        return cleaned_fallback
    
    def interactive_test(self):
        """交互式测试模式"""
        print("\n🎯 进入交互式测试模式")
        print("输入两个句子来测试提示词融合功能")
        print("输入 'quit' 或 'exit' 退出")
        print("=" * 50)
        
        while True:
            try:
                # Get first prompt
                prompt1 = input("\n请输入第一个句子: ").strip()
                if prompt1.lower() in ['quit', 'exit', '退出']:
                    break
                
                if not prompt1:
                    print("⚠️ 句子不能为空，请重新输入")
                    continue
                
                # Get second prompt
                prompt2 = input("请输入第二个句子: ").strip()
                if prompt2.lower() in ['quit', 'exit', '退出']:
                    break
                
                if not prompt2:
                    print("⚠️ 句子不能为空，请重新输入")
                    continue
                
                # Merge prompts
                print("\n" + "=" * 50)
                merged_result = self.merge_prompts_with_ollama(prompt1, prompt2)
                print("=" * 50)
                print(f"🎉 融合结果: {merged_result}")
                print("=" * 50)
                
            except KeyboardInterrupt:
                print("\n\n👋 用户中断，退出程序")
                break
            except EOFError:
                print("\n\n👋 输入结束，退出程序")
                break
            except Exception as e:
                print(f"\n❌ 发生错误: {e}")
    
    def batch_test(self, test_cases: list):
        """批量测试模式"""
        print(f"\n🔄 开始批量测试 ({len(test_cases)}个测试用例)")
        print("=" * 50)
        
        for i, (prompt1, prompt2) in enumerate(test_cases, 1):
            print(f"\n📝 测试用例 {i}/{len(test_cases)}")
            print("-" * 30)
            
            merged_result = self.merge_prompts_with_ollama(prompt1, prompt2)
            
            print(f"结果 {i}: {merged_result}")
            print("-" * 30)


def main():
    """主函数"""
    print("🦋 Prompt Merger Tester - Ollama提示词融合测试工具")
    print("=" * 60)
    
    # Initialize tester
    tester = PromptMergerTester()
    
    # Test Ollama connection
    if not tester.test_ollama_connection():
        print("❌ Ollama连接失败，无法继续测试")
        return
    
    # Check command line arguments
    if len(sys.argv) == 3:
        # Direct test mode with two arguments
        prompt1 = sys.argv[1]
        prompt2 = sys.argv[2]
        print(f"\n🎯 直接测试模式")
        print("=" * 50)
        result = tester.merge_prompts_with_ollama(prompt1, prompt2)
        print("=" * 50)
        print(f"🎉 最终结果: {result}")
        
    elif len(sys.argv) == 2 and sys.argv[1] == "--batch":
        # Batch test mode with predefined test cases
        test_cases = [
            ("一只美丽的蝴蝶", "在花园里飞舞"),
            ("红色的玫瑰", "散发着香味"),
            ("夜晚的星空", "闪烁着光芒"),
            ("温暖的阳光", "照射在大地上"),
            ("古老的城堡", "矗立在山顶")
        ]
        tester.batch_test(test_cases)
        
    else:
        # Interactive mode
        tester.interactive_test()
    
    print("\n👋 测试完成，再见！")


if __name__ == "__main__":
    main()