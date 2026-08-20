import re

with open('step4_carbon_greenscore.py', encoding='utf-8') as f:
    content = f.read()

old_block = re.search(
    r'tracker = EmissionsTracker\(.*?\)',
    content, re.DOTALL
)

if old_block:
    content = content[:old_block.start()] + content[old_block.end():]

new_tracker = """    tracker = EmissionsTracker(
        project_name       = f"GreenEDM_{model_name}",
        output_dir         = "greenedm_outputs/carbon_logs",
        output_file        = f"{model_name}_emissions.csv",
        measure_power_secs = 0.5,
        log_level          = "warning",
        save_to_file       = True,
        tracking_mode      = "machine",
        co2_signal_api_call_interval = 0
    )"""

content = content.replace(
    '    os.makedirs("greenedm_outputs/carbon_logs", exist_ok=True)',
    '    os.makedirs("greenedm_outputs/carbon_logs", exist_ok=True)\n\n' + new_tracker
)

with open('step4_carbon_greenscore.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Fixed successfully!")

# Verify
lines = open('step4_carbon_greenscore.py', encoding='utf-8').readlines()
for i, l in enumerate(lines[38:60], 39):
    print(f'{i:3}| {l}', end='')
