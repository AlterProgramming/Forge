"""Answer-format sensitivity. Supply the unsolved equation as a fixed
assistant prefix. Same user prompts and frozen weights as the direct arm.
"""
import qwen_discovery as engine
original_template=engine.encode
def with_equation(user):
    assert user.startswith("Compute ") and ". Respond" in user
    expression=user[len("Compute "):].split(". Respond",1)[0]
    return original_template(user)+expression+" = "
if __name__=="__main__":
    engine.encode=with_equation
    engine.POINTS=[t for t in engine.POINTS if t<=1680]
    engine.CONTACT=[t for t in engine.CONTACT if t<=1680]
    with engine.torch.inference_mode():
        engine.run()
