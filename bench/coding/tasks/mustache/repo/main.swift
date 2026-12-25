let template = try Template("Hello {{name}}!\n")
print(template.render(["name": "world"]), terminator: "")
