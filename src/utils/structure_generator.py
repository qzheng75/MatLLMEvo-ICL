"""Structure Generator for MatLLMSearch using SDE-harness framework"""

import json
import re
import numpy as np
import time
import threading
from typing import List, Dict, Any, Optional
from pathlib import Path

# Initialize Weave for tracing
try:
    import weave
    weave.init("matllmsearch-generation")
except ImportError:
    pass
except Exception as e:
    pass

from pymatgen.core.structure import Structure
from pymatgen.core.lattice import Lattice

from ..core.generation import Generation
from ..core.prompt import Prompt
from .config import (
    PROMPT_PATTERN_CSG,
    PROMPT_PATTERN_CSG_ZEROSHOT,
    PROMPT_PATTERN_CSP,
    PROMPT_PATTERN_CSP_ZEROSHOT,
)


class StructureGenerator:
    """Structure generator that integrates with SDE-harness Generation framework"""
    
    def __init__(self, model: str, temperature: float = 1.0, max_tokens: int = 8000,
                 fmt: str = "poscar", task: str = "csg", args: Any = None):
        
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.fmt = fmt
        self.task = task
        self.args = args
        
        current_file = Path(__file__).resolve()
        project_root = current_file.parent.parent.parent
        config_dir = project_root / "config"
        
        models_file = config_dir / "models.yaml"
        credentials_file = config_dir / "credentials.yaml"
        
        if not models_file.exists():
            raise FileNotFoundError(
                f"Models configuration file not found: {models_file}\n"
                f"Current file: {current_file}\n"
                f"Project root: {project_root}\n"
                f"Config dir: {config_dir}"
            )
        if not credentials_file.exists():
            raise FileNotFoundError(
                f"Credentials file not found: {credentials_file}\n"
                f"Current file: {current_file}\n"
                f"Project root: {project_root}\n"
                f"Config dir: {config_dir}"
            )
        
        self.generator = Generation(
            models_file=str(models_file),
            credentials_file=str(credentials_file), 
            model_name=model
        )

        is_local_model = model.startswith("local/") or not any(x in model for x in ["openai", "anthropic", "gemini", "deepseek"])
        
        if is_local_model:
            self.gen_args = {
                "temperature": temperature,
                "max_new_tokens": max_tokens,
                "truncation": True
            }
        else:
            self.gen_args = {
                "temperature": temperature,
                "max_tokens": max_tokens
            }
        
        self._init_prompt_templates()
    
    def _init_prompt_templates(self) -> None:
        """Initialize SDE-Harness Prompt templates with custom MatLLMSearch templates"""
        
        # CSG Zero-shot template
        self.csg_zeroshot_prompt = Prompt(
            custom_template=PROMPT_PATTERN_CSG_ZEROSHOT,
            default_vars={
                "fmt": self.fmt,
                "random_seed": getattr(self.args, 'seed', 42)
            }
        )
        
        self.csg_prompt = Prompt(
            custom_template=PROMPT_PATTERN_CSG,
            default_vars={
                "fmt": self.fmt,
                "rep_size": 5  # Will be updated per call
            }
        )
        
        self.csp_prompt = Prompt(
            custom_template=PROMPT_PATTERN_CSP,
            default_vars={
                "fmt": self.fmt,
                "compound": getattr(self.args, 'compound', 'Unknown'),
                "rep_size": 5  # Will be updated per call
            }
        )

        self.csp_zeroshot_prompt = Prompt(
            custom_template=PROMPT_PATTERN_CSP_ZEROSHOT,
            default_vars={
                "fmt": self.fmt,
                "compound": getattr(self.args, 'compound', 'Unknown'),
            }
        )
    
    def build_instructions(
        self,
        parent_structures: List[Structure],
        num_offspring: int = 5,
    ) -> List[str]:
        """Build generation instructions without executing them."""
        if not parent_structures or len(parent_structures) == 0:
            if self.task == "csp":
                zeroshot_instruction = self.csp_zeroshot_prompt.build()
            else:
                zeroshot_instruction = self.csg_zeroshot_prompt.build()
            return [zeroshot_instruction] * self.args.population_size

        input_groups = self._group_structures(parent_structures)
        return self._prepare_instructions_with_prompt(input_groups, num_offspring)

    def generate_from_instructions(self, instructions: List[str]) -> List[Structure]:
        """Generate structures from caller-provided prompt instructions."""
        if not instructions:
            self._last_token_usage = []
            self._last_generation_errors = []
            self._last_generation_records = []
            return []

        responses = []
        token_usage_list = []
        generation_errors = []

        for i, instruction in enumerate(instructions):
            try:
                result = self.generator.generate(
                    prompt=instruction,
                    model_name=self.model,
                    **self.gen_args
                )
                response_text = result.get("text", "") if isinstance(result, dict) else str(result)
                responses.append(response_text)

                if isinstance(result, dict) and "usage" in result:
                    usage = result["usage"]
                    if usage is not None:
                        token_usage_list.append({
                            "input_tokens": usage.get("prompt_tokens", usage.get("input_tokens", 0)),
                            "output_tokens": usage.get("completion_tokens", usage.get("output_tokens", 0)),
                            "total_tokens": usage.get("total_tokens", 0)
                        })
                    else:
                        estimated_input = self._estimate_tokens(instruction)
                        estimated_output = self._estimate_tokens(response_text)
                        token_usage_list.append({
                            "input_tokens": estimated_input,
                            "output_tokens": estimated_output,
                            "total_tokens": estimated_input + estimated_output
                        })
                else:
                    estimated_input = self._estimate_tokens(instruction)
                    estimated_output = self._estimate_tokens(response_text)
                    token_usage_list.append({
                        "input_tokens": estimated_input,
                        "output_tokens": estimated_output,
                        "total_tokens": estimated_input + estimated_output
                    })
                generation_errors.append(None)

            except Exception as e:
                print(f"Generation error for instruction {i+1}: {e}")
                if i == 0:  # Show full error for first failure
                    import traceback
                    print(f"Full traceback:")
                    traceback.print_exc()
                    print(f"Model: {self.model}")
                    print(f"Gen args: {self.gen_args}")
                responses.append("")
                token_usage_list.append({
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0
                })
                generation_errors.append(str(e))

        self._last_token_usage = token_usage_list
        self._last_generation_errors = generation_errors

        if responses and all(not response for response in responses) and any(generation_errors):
            first_error = next(
                (error for error in generation_errors if error),
                "unknown generation failure",
            )
            raise RuntimeError(
                f"All {len(instructions)} generation calls failed. First error: {first_error}"
            )

        structures, generation_records = self._parse_responses_with_metadata(
            instructions=instructions,
            responses=responses,
            token_usage_list=token_usage_list,
        )
        for generation_record, generation_error in zip(generation_records, generation_errors):
            generation_record["error"] = generation_error
        self._last_generation_records = generation_records

        return structures

    def generate(self, parent_structures: List[Structure], num_offspring: int = 5) -> List[Structure]:
        """Generate new structures based on parent structures"""
        instructions = self.build_instructions(parent_structures, num_offspring)
        return self.generate_from_instructions(instructions)

    def structure_to_string(self, structure: Structure) -> str:
        """Public wrapper for serializing a structure in the configured format."""
        return self._structure_to_string(structure)
    
    def _group_structures(self, structures: List[Structure]) -> List[List[Structure]]:
        """Group structures for context-aware generation"""
        parent_size = getattr(self.args, 'parent_size', 2)
        groups = []
        
        for i in range(0, len(structures), parent_size):
            group = structures[i:i + parent_size]
            groups.append(group)
        
        return groups
    
    def _prepare_instructions_with_prompt(self, input_groups: List[List[Structure]], num_offspring: int) -> List[str]:
        """Prepare instructions using SDE-Harness Prompt class"""
        instructions = []
        
        for group in input_groups:
            input_json = self._structures_to_json(group)
            
            if self.task == "csg":
                self.csg_prompt.add_vars(
                    input=input_json,
                    rep_size=num_offspring
                )
                instruction = self.csg_prompt.build()
                
            elif self.task == "csp":
                self.csp_prompt.add_vars(
                    input=input_json,
                    rep_size=num_offspring
                )
                instruction = self.csp_prompt.build()
                
            else:
                self.csg_prompt.add_vars(
                    input=input_json,
                    rep_size=num_offspring
                )
                instruction = self.csg_prompt.build()
            
            instructions.append(instruction)
        
        return instructions
    
    def _structures_to_json(self, structures: List[Structure]) -> str:
        """Convert structures to JSON format for prompting"""
        structures_dict = {}
        
        for i, structure in enumerate(structures):
            if structure is None:
                continue
                
            structure_str = self._structure_to_string(structure)
            structures_dict[str(i)] = {
                "formula": structure.composition.reduced_formula,
                self.fmt: structure_str
            }
        
        return json.dumps(structures_dict, indent=2)
    
    def _structure_to_string(self, structure: Structure) -> str:
        """Convert Structure to formatted string"""
        if self.fmt.lower() == 'poscar':
            return self._to_poscar_string(structure)
        elif self.fmt.lower() == 'cif':
            return str(structure.to(fmt='cif'))
        else:
            return str(structure.to(fmt=self.fmt))
    
    def _to_poscar_string(self, structure: Structure, precision: int = 8) -> str:
        """Convert Structure to POSCAR format string"""
        species = []
        counts = []
        current_sp = None
        count = 0
        
        for site in structure:
            if site.species_string != current_sp:
                if current_sp is not None:
                    species.append(current_sp)
                    counts.append(count)
                current_sp = site.species_string
                count = 1
            else:
                count += 1
        
        species.append(current_sp)
        counts.append(count)
        
        fmt_str = f"{{:.{precision}f}}"
        
        lines = [
            " ".join(f"{sp}{cnt}" for sp, cnt in zip(species, counts)),
            "1.0",
            "\\n".join("  " + " ".join(fmt_str.format(x) for x in row) 
                     for row in structure.lattice.matrix),
            " ".join(species),
            " ".join(map(str, counts)),
            "direct",
            "\\n".join("   " + " ".join(fmt_str.format(x) for x in site.frac_coords) + 
                     f" {site.species_string}" for site in structure)
        ]
        
        return "\\n".join(lines)
    
    def _parse_structures_from_responses(self, responses: List[str]) -> List[Structure]:
        """Parse Structure objects from LLM responses"""
        structures = []
        
        for response in responses:
            response_structures = self._parse_single_response(response)
            structures.extend(response_structures)
        
        return structures

    def _parse_responses_with_metadata(
        self,
        instructions: List[str],
        responses: List[str],
        token_usage_list: List[Dict[str, int]],
    ) -> tuple[List[Structure], List[Dict[str, Any]]]:
        """Parse responses while preserving prompt/response and child-level metadata."""
        structures = []
        generation_records = []

        for instruction_index, (instruction, response, token_usage) in enumerate(
            zip(instructions, responses, token_usage_list)
        ):
            parsed_children = []
            parsed_records = self._parse_single_response_with_metadata(response)

            for local_child_index, parsed_record in enumerate(parsed_records):
                structure = parsed_record.get("structure")
                if structure is None:
                    continue

                global_child_index = len(structures)
                structures.append(structure)
                parsed_children.append(
                    {
                        "global_child_index": global_child_index,
                        "local_child_index": local_child_index,
                        "match_index": parsed_record.get("match_index"),
                        "raw_structure_text": parsed_record.get("raw_structure_text", ""),
                        "normalized_structure_text": parsed_record.get("normalized_structure_text", ""),
                        "structure": structure,
                    }
                )

            generation_records.append(
                {
                    "instruction_index": instruction_index,
                    "instruction": instruction,
                    "response": response,
                    "token_usage": token_usage,
                    "parsed_children": parsed_children,
                    "parsed_children_count": len(parsed_children),
                }
            )

        return structures, generation_records
    
    def _parse_single_response(self, response: str) -> List[Structure]:
        """Parse structures from a single response - simple approach looking for format pattern"""
        return [
            record["structure"]
            for record in self._parse_single_response_with_metadata(response)
            if record.get("structure") is not None
        ]

    def _parse_single_response_with_metadata(self, response: str) -> List[Dict[str, Any]]:
        """Parse structures from a single response with raw/normalized text metadata."""
        structures = []
        
        import re
        pattern = rf'"{self.fmt}"\s*:\s*"([^"]*(?:\\.[^"]*)*?)(?:"|$|(?=\s*}}))' 
        matches = re.finditer(pattern, response, re.IGNORECASE | re.DOTALL)
        
        for match_index, match in enumerate(matches):
            raw_structure_text = match.group(1)
            try:
                structure_content = raw_structure_text
                
                structure_content = structure_content.replace('\\\\n', '\n')
                structure_content = structure_content.replace('\\n', '\n')
                
                structure_content = structure_content.replace('\\"', '"')
                structure_content = structure_content.replace('\\\\', '\\')
                
                if self.fmt.lower() == 'poscar':
                    structure_content = self._fix_poscar_counts(structure_content)
                
                structure = Structure.from_str(structure_content, fmt=self.fmt)
                if self._validate_structure(structure):
                    structures.append(
                        {
                            "match_index": match_index,
                            "raw_structure_text": raw_structure_text,
                            "normalized_structure_text": structure_content,
                            "structure": structure,
                        }
                    )
                    
            except Exception as e:
                continue
        
        return structures
    
    def _fix_poscar_counts(self, poscar_content: str) -> str:
        """Fix POSCAR by reconstructing atom counts from actual coordinate lines"""
        lines = poscar_content.strip().split('\n')
        
        if len(lines) < 8:
            return poscar_content
            
        try:
            coord_start_idx = -1
            for i, line in enumerate(lines):
                if line.strip().lower() in ['direct', 'cartesian']:
                    coord_start_idx = i + 1
                    break
            
            if coord_start_idx == -1:
                return poscar_content
            
            element_counts = {}
            for i in range(coord_start_idx, len(lines)):
                line = lines[i].strip()
                if not line:
                    continue
                    
                parts = line.split()
                if len(parts) >= 4:
                    element = parts[3]
                    element_counts[element] = element_counts.get(element, 0) + 1
            
            if not element_counts:
                return poscar_content
            
            formula = ""
            for element, count in element_counts.items():
                formula += f"{element}{count} "
            lines[0] = formula.strip()
            
            elements = list(element_counts.keys())
            if len(lines) > 5:
                lines[5] = " ".join(elements)
            
            counts = [str(element_counts[el]) for el in elements]
            if len(lines) > 6:
                lines[6] = " ".join(counts)
            
            return '\n'.join(lines)
            
        except Exception:
            return poscar_content
    
    def _clean_json_response(self, response: str) -> str:
        """Clean JSON response from LLM"""
        response = re.sub(r'```.*?\\n|```|\\[|\\]', '', response)
        response = re.sub(r'["""]', '"', response)
        response = re.sub(r'(\\{)(\\d+)(:)', r'\\1"\\2"\\3', response)
        
        return response.strip()
    
    def _extract_structure_strings(self, text: str) -> List[str]:
        """Extract structure strings from JSON response"""
        pattern = r'"' + self.fmt + r'":\\s*"([^"]*?)(?:"\\s*}|\\Z)'
        matches = re.finditer(pattern, text, re.IGNORECASE)
        
        structure_strings = []
        for match in matches:
            struct_str = match.group(1).replace('\\\\n', '\\n').strip()
            if struct_str:
                structure_strings.append(struct_str)
        
        return structure_strings
    
    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation: ~4 characters per token (approximate)"""
        if not text:
            return 0
        return max(1, len(text) // 4)
    
    def _validate_structure(self, structure: Structure) -> bool:
        """Basic structure validation"""
        try:
            if structure.composition.num_atoms <= 0:
                return False
            
            if structure.volume <= 0 or structure.volume >= 30 * structure.composition.num_atoms:
                return False
            
            if not structure.is_3d_periodic:
                return False
            
            return True
            
        except Exception:
            return False
