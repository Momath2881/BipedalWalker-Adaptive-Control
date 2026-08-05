from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

def create_presentation():
    prs = Presentation()
    
    # Theme colors
    DARK_BLUE = RGBColor(3, 105, 161)
    LIGHT_BLUE_BG = RGBColor(240, 248, 255) # Alice Blue
    CODE_COLOR = RGBColor(30, 41, 59)

    title_slide_layout = prs.slide_layouts[0]
    bullet_slide_layout = prs.slide_layouts[1]

    def set_background(slide):
        background = slide.background
        fill = background.fill
        fill.solid()
        fill.fore_color.rgb = LIGHT_BLUE_BG

    def format_title(title_shape):
        title_shape.text_frame.paragraphs[0].font.color.rgb = DARK_BLUE
        title_shape.text_frame.paragraphs[0].font.bold = True

    # --- Slide 1: Title ---
    slide1 = prs.slides.add_slide(title_slide_layout)
    set_background(slide1)
    title = slide1.shapes.title
    subtitle = slide1.placeholders[1]

    title.text = "Optimal and Adaptive Control of a Bipedal Robot (BipedalWalker-v3)\nin Unstable Environments"
    format_title(title)
    title.text_frame.paragraphs[0].font.size = Pt(32)

    subtitle.text = (
        "Supervisor: Dr. Abdi\n"
        "Presenter: Mohaddeseh Emadi\n\n"
        "Mathematical Problem Definition:\n"
        "• State Space: S ∈ R^24 (Includes: Joint angles, angular velocities, ground contact sensors, and 10 LIDAR sensors)\n"
        "• Action Space: A ∈ [-1, 1]^4 (Continuous torque control of hip and knee joints)\n"
        "• Baseline Success Criteria: Achieving an average reward of ≥ 300 over 100 consecutive episodes."
    )
    for p in subtitle.text_frame.paragraphs:
        p.alignment = PP_ALIGN.LEFT
        p.font.size = Pt(16)

    # --- Slide 2: Baseline Architecture ---
    slide2 = prs.slides.add_slide(bullet_slide_layout)
    set_background(slide2)
    slide2.shapes.title.text = "Baseline Model Architecture and Initial Convergence"
    format_title(slide2.shapes.title)
    
    tf2 = slide2.placeholders[1].text_frame
    tf2.text = "• Algorithm Selection: Proximal Policy Optimization (PPO)\n"
    tf2.text += "• Engineering Reasons for PPO:\n"
    tf2.text += "    - High stability in continuous action spaces.\n"
    tf2.text += "    - Prevents destructive updates and robot overturning via the clip_range mechanism.\n"
    tf2.text += "• Neural Network Architecture (Actor-Critic): Two hidden layers with 256 neurons ([256, 256]).\n"
    
    # Code block text box
    left = Inches(1)
    top = Inches(4.5)
    width = Inches(8)
    height = Inches(2)
    txBox = slide2.shapes.add_textbox(left, top, width, height)
    tf_code = txBox.text_frame
    tf_code.text = (
        "# PPO algorithm hyperparameters tailored for continuous action spaces\n"
        "ppo_hyperparams = {\n"
        "    'learning_rate': 3e-4, 'n_steps': 2048, 'clip_range': 0.2,\n"
        "    'ent_coef': 0.001, 'policy_kwargs': dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))\n"
        "}\n"
        "# Create 4 parallel environments for faster data collection\n"
        "train_env = make_vec_env('BipedalWalker-v3', n_envs=4)"
    )
    for p in tf_code.paragraphs:
        p.font.name = 'Courier New'
        p.font.size = Pt(12)
        p.font.color.rgb = CODE_COLOR

    # --- Slide 3: Dynamic Challenges ---
    slide3 = prs.slides.add_slide(bullet_slide_layout)
    set_background(slide3)
    slide3.shapes.title.text = "Phase 2: Dynamic Disturbances via Software Engineering (Wrappers)"
    format_title(slide3.shapes.title)
    
    tf3 = slide3.placeholders[1].text_frame
    tf3.text = "• Reason for using Wrappers: Maintaining Clean Code architecture and avoiding direct modifications to the gymnasium core.\n"
    tf3.text += "• Wind Challenge: Applying random horizontal force (50 to 150 Newtons) every 80 to 120 steps.\n"
    tf3.text += "• Limping Challenge: Utilizing Gaussian noise with an oscillating mean (to simulate variable joint pain)."

    txBox3 = slide3.shapes.add_textbox(Inches(1), Inches(4.5), Inches(8), Inches(2))
    tf_code3 = txBox3.text_frame
    tf_code3.text = (
        "# Dynamic Gaussian Limping (Simulating worsening/recovering injury)\n"
        "mean_reduction = 0.45 + 0.25 * np.sin(self.current_step / 2000.0)\n"
        "reduction_factor = np.random.normal(loc=mean_reduction, scale=self.std_dev)\n\n"
        "# Applying Force in SuddenWindWrapper\n"
        "return SuddenWindWrapper(base_env, min_force=50.0, max_force=150.0)"
    )
    for p in tf_code3.paragraphs: p.font.name, p.font.size, p.font.color.rgb = 'Courier New', Pt(12), CODE_COLOR

    # --- Slide 4: Planetary Physics ---
    slide4 = prs.slides.add_slide(bullet_slide_layout)
    set_background(slide4)
    slide4.shapes.title.text = "Adaptation to Planetary Physics & Solving Local Minima"
    format_title(slide4.shapes.title)
    
    tf4 = slide4.placeholders[1].text_frame
    tf4.text = "• Energy Challenge: Fine-tuning penalty coefficients to prevent suicidal behavior in the robot.\n"
    tf4.text += "• Gravity Challenge: Transfer Learning from Earth to the Moon (low gravity and extended flight phase)."

    txBox4 = slide4.shapes.add_textbox(Inches(1), Inches(4.5), Inches(8), Inches(2))
    tf_code4 = txBox4.text_frame
    tf_code4.text = (
        "# Balancing penalties to prevent 'suicide' behavior (Local Minima)\n"
        "return EnergyOptimizationWrapper(\n"
        "    base_env, smoothness_penalty_scale=0.3, energy_penalty_scale=0.05\n"
        ")\n\n"
        "# Transfer learning to Moon Gravity\n"
        "model.learn(total_timesteps=500_000, callback=eval_callback)"
    )
    for p in tf_code4.paragraphs: p.font.name, p.font.size, p.font.color.rgb = 'Courier New', Pt(12), CODE_COLOR

    # --- Slide 5: LIDAR Navigation ---
    slide5 = prs.slides.add_slide(bullet_slide_layout)
    set_background(slide5)
    slide5.shapes.title.text = "Uneven Terrain Navigation using Curriculum Learning"
    format_title(slide5.shapes.title)
    
    tf5 = slide5.placeholders[1].text_frame
    tf5.text = "• Problem-Solving Strategy:\n"
    tf5.text += "    - Reduced Initial Difficulty (Curriculum Learning): Changing noise amplitude to 0.08 for learning basic concepts.\n"
    tf5.text += "    - Entropy Injection: Forcing the network to explore new joint angles to overcome obstacles."

    txBox5 = slide5.shapes.add_textbox(Inches(1), Inches(4.5), Inches(8), Inches(2))
    tf_code5 = txBox5.text_frame
    tf_code5.text = (
        "# FIX 1: Curriculum Learning (Mild bumps for initial LIDAR adaptation)\n"
        "return UnevenTerrainBipedalWalker(noise_amplitude=0.08)\n\n"
        "# FIX 2: Hyperparameter Tuning for Forced Exploration\n"
        "model = PPO.load(baseline_model_path, custom_objects={'ent_coef': 0.01, 'learning_rate': 0.0001})"
    )
    for p in tf_code5.paragraphs: p.font.name, p.font.size, p.font.color.rgb = 'Courier New', Pt(12), CODE_COLOR

    # Helper to add analysis slides
    def add_analysis_slide(title_text, content_text):
        sl = prs.slides.add_slide(bullet_slide_layout)
        set_background(sl)
        sl.shapes.title.text = title_text
        format_title(sl.shapes.title)
        tf = sl.placeholders[1].text_frame
        tf.text = content_text
        
        # Add placeholder box for images
        txBox = sl.shapes.add_textbox(Inches(1), Inches(4.5), Inches(8), Inches(2))
        txBox.text_frame.text = "[ PLACE GRAPHS/IMAGES HERE ]"
        for p in txBox.text_frame.paragraphs:
            p.font.color.rgb = RGBColor(150, 150, 150)
            p.alignment = PP_ALIGN.CENTER

    add_analysis_slide(
        "Phase 3 (Part 1): Baseline Convergence & LIDAR Processing Challenge",
        "Key Points:\n"
        "• Baseline Model: Rapid convergence to a reward of 301 and a reduction in episode length to 800 steps (speed optimization).\n"
        "• Uneven Terrain: High reward fluctuation (250 to 290) due to the random nature of obstacles."
    )

    add_analysis_slide(
        "Phase 3 (Part 2): Adapting to Variable Physics & Energy Control",
        "Key Points:\n"
        "• Energy Challenge: Chart scale shift (from negative to 63) and increased episode length for smooth movement.\n"
        "• Moon Gravity: Initial Transfer Shock and increased episode length due to the extended flight phase.\n"
        "• Sine-Wave Gravity: Severe fluctuations correlating with physical changes."
    )

    add_analysis_slide(
        "Phase 3 (Part 3): Reacting to Dynamic Disturbances & Systematic Defects",
        "Key Points:\n"
        "• Wind Challenge: Saw-tooth fluctuation due to the instantaneous nature of the wind.\n"
        "• Limping Challenge: Discovering local minima and experiencing a severe drop in reward when the injury intensifies."
    )

    # --- Slide 9: Sensitivity Analysis Design ---
    slide9 = prs.slides.add_slide(bullet_slide_layout)
    set_background(slide9)
    slide9.shapes.title.text = "Hyperparameter Sensitivity Analysis in Unknown Environments"
    format_title(slide9.shapes.title)
    
    tf9 = slide9.placeholders[1].text_frame
    tf9.text = "• Experimental Conditions: Using uneven terrain with mild noise (noise_amplitude=0.08) to isolate parameter impacts.\n"
    tf9.text += "• Comparative Scenarios (500k training steps):\n"
    tf9.text += "    - Default Params: ent_coef: 0.0 , learning_rate: 0.0003\n"
    tf9.text += "    - High Entropy Injection: ent_coef: 0.01 , learning_rate: 0.0003\n"
    tf9.text += "    - Cautious Learning (Low LR): ent_coef: 0.0 , learning_rate: 0.00005"

    txBox9 = slide9.shapes.add_textbox(Inches(1), Inches(5.0), Inches(8), Inches(2))
    tf_code9 = txBox9.text_frame
    tf_code9.text = (
        "# 3 different scenarios to generate comparative learning curves\n"
        "scenarios = {\n"
        "    '1_Default': {'ent_coef': 0.0, 'learning_rate': 0.0003},\n"
        "    '2_High_Entropy': {'ent_coef': 0.01, 'learning_rate': 0.0003},\n"
        "    '3_Low_LR': {'ent_coef': 0.0, 'learning_rate': 0.00005}\n"
        "}\n"
        "# Transfer learning from baseline\n"
        "model = PPO.load(baseline_model_path, custom_objects=params)"
    )
    for p in tf_code9.paragraphs: p.font.name, p.font.size, p.font.color.rgb = 'Courier New', Pt(12), CODE_COLOR

    # --- Slide 10: Comparative Analysis ---
    add_analysis_slide(
        "Balancing Exploration vs. Exploitation",
        "Key Points:\n"
        "• Default Model: Displays classic balance; an initial drop to explore the environment, followed by a rapid jump to a reward of 229.\n"
        "• High Entropy: Severe fluctuation and reward drop. Inability to converge due to forced, excessive exploration.\n"
        "• Low Learning Rate (Low LR): The most stable and smooth growth trend. Achieved the highest reward (230.5) due to small, cautious weight updates."
    )

    prs.save('BipedalWalker_Presentation.pptx')
    print("✅ PowerPoint file 'BipedalWalker_Presentation.pptx' created successfully!")

if __name__ == '__main__':
    create_presentation()