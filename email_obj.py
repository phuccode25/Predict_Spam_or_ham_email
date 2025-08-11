class Email:
    def __init__(self,label,text):
        self.label = label
        self.text = text
    def __repr__(self):
        return f"Email(label={self.label},text = {self.text[:30]}...)"
    